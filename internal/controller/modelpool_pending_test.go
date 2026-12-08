/*
Copyright 2025.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package controller

import (
	"context"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// writeOrderRecorder records every patch the reconciler sends, in order, from
// both the object surface and the status subresource. A normal patchRecorder
// only sees the former, and the order between the two is exactly what these
// tests are about.
type writeOrderRecorder struct {
	client.Client
	writes []string
}

func (r *writeOrderRecorder) record(patch client.Patch, obj client.Object) {
	if data, err := patch.Data(obj); err == nil {
		r.writes = append(r.writes, string(data))
	}
}

func (r *writeOrderRecorder) Patch(ctx context.Context, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
	r.record(patch, obj)
	return r.Client.Patch(ctx, obj, patch, opts...)
}

func (r *writeOrderRecorder) Status() client.SubResourceWriter {
	return &writeOrderStatusWriter{SubResourceWriter: r.Client.Status(), rec: r}
}

type writeOrderStatusWriter struct {
	client.SubResourceWriter
	rec *writeOrderRecorder
}

func (w *writeOrderStatusWriter) Patch(ctx context.Context, obj client.Object, patch client.Patch, opts ...client.SubResourcePatchOption) error {
	w.rec.record(patch, obj)
	return w.SubResourceWriter.Patch(ctx, obj, patch, opts...)
}

// swapFixture is the state a swap starts from: the incumbent owns the slot and
// runs, and the router has just scaled the target up by writing spec.replicas.
type swapFixture struct {
	client     *writeOrderRecorder
	reconciler *ModelPoolReconciler
	poolKey    types.NamespacedName
}

func newSwapFixture(t *testing.T, residentReady bool, pending string, pendingSince *metav1.Time, holdIncumbentPod bool) *swapFixture {
	t.Helper()

	scheme := runtime.NewScheme()
	if err := inferencev1alpha1.AddToScheme(scheme); err != nil {
		t.Fatalf("scheme: %v", err)
	}
	if err := corev1.AddToScheme(scheme); err != nil {
		t.Fatalf("scheme: %v", err)
	}

	residentPhase := "Stopped"
	if residentReady {
		residentPhase = PhaseReady
	}
	resident := &inferencev1alpha1.InferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: "resident", Namespace: "llmpool"},
		Spec:       inferencev1alpha1.InferenceServiceSpec{ModelRef: "resident-model", Replicas: ptr.To(int32(1))},
		Status:     inferencev1alpha1.InferenceServiceStatus{Phase: residentPhase},
	}
	// The target carries the router's activation in spec.replicas. When the
	// reconciler decides to hold it at zero, that activation disappears from the
	// replica count, which is why the intent has to live in status.
	target := &inferencev1alpha1.InferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: "target", Namespace: "llmpool"},
		Spec:       inferencev1alpha1.InferenceServiceSpec{ModelRef: "target-model", Replicas: ptr.To(int32(1))},
		Status:     inferencev1alpha1.InferenceServiceStatus{Phase: "Creating"},
	}
	pool := &inferencev1alpha1.ModelPool{
		ObjectMeta: metav1.ObjectMeta{Name: "slot", Namespace: "llmpool"},
		Spec: inferencev1alpha1.ModelPoolSpec{
			GPU:          1,
			SwapPolicy:   inferencev1alpha1.ModelPoolSwapPolicySticky,
			Default:      "resident",
			SwapBudget:   &metav1.Duration{Duration: 15 * time.Minute},
			ReclaimAfter: &metav1.Duration{Duration: time.Hour},
			Members: []inferencev1alpha1.ModelPoolMember{
				{InferenceServiceRef: corev1.LocalObjectReference{Name: "resident"}},
				{InferenceServiceRef: corev1.LocalObjectReference{Name: "target"}},
			},
		},
		Status: inferencev1alpha1.ModelPoolStatus{
			Phase:          inferencev1alpha1.ModelPoolPhaseReady,
			ResidentMember: "resident",
			PendingMember:  pending,
			PendingSince:   pendingSince,
		},
	}

	objects := []client.Object{resident, target, pool}
	if holdIncumbentPod {
		// A Running incumbent Pod is what keeps othersClear false and holds the
		// target at zero for that reconcile.
		objects = append(objects, &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "resident-pod",
				Namespace: "llmpool",
				Labels: map[string]string{
					"app":                           "resident",
					"inference.llmkube.dev/service": "resident",
				},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		})
	}

	base := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(objects...).
		WithStatusSubresource(&inferencev1alpha1.ModelPool{}, &inferencev1alpha1.InferenceService{}).
		Build()
	recorder := &writeOrderRecorder{Client: base}
	r := &ModelPoolReconciler{
		Client:    recorder,
		APIReader: recorder,
		Scheme:    scheme,
		IdleCheck: func(context.Context, *inferencev1alpha1.InferenceService) (bool, error) {
			return true, nil
		},
	}
	return &swapFixture{
		client:     recorder,
		reconciler: r,
		poolKey:    types.NamespacedName{Name: "slot", Namespace: "llmpool"},
	}
}

func (f *swapFixture) reconcile(t *testing.T) {
	t.Helper()
	if _, err := f.reconciler.Reconcile(context.Background(), reconcile.Request{NamespacedName: f.poolKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
}

func (f *swapFixture) replicas(t *testing.T, name string) int32 {
	t.Helper()
	isvc := &inferencev1alpha1.InferenceService{}
	if err := f.client.Get(context.Background(), types.NamespacedName{Name: name, Namespace: "llmpool"}, isvc); err != nil {
		t.Fatalf("get %s: %v", name, err)
	}
	return replicasOf(isvc)
}

func (f *swapFixture) pool(t *testing.T) *inferencev1alpha1.ModelPool {
	t.Helper()
	pool := &inferencev1alpha1.ModelPool{}
	if err := f.client.Get(context.Background(), f.poolKey, pool); err != nil {
		t.Fatalf("get pool: %v", err)
	}
	return pool
}

// indexOfWrite returns the position of the first recorded patch whose body
// contains all of the given fragments, or -1.
func indexOfWrite(writes []string, fragments ...string) int {
	for i, w := range writes {
		matched := true
		for _, f := range fragments {
			if !strings.Contains(w, f) {
				matched = false
				break
			}
		}
		if matched {
			return i
		}
	}
	return -1
}

// TestSwapIntentIsPersistedBeforeMemberReplicas covers the lost swap behind a
// request for a model the pool is not currently serving. The reconciler holds
// the target at zero while the incumbent's Pod drains, and that replica write
// must not be what tells it which member is wanted: a reconcile triggered by
// the write can read the pool from the cache before status.pendingMember for
// that same swap has landed, see no activation either (both members are at
// zero), and hand the slot back to the incumbent. Recording the intent first
// means the reconcile that follows the write already sees it.
func TestSwapIntentIsPersistedBeforeMemberReplicas(t *testing.T) {
	f := newSwapFixture(t, true, "", nil, true)
	f.reconcile(t)

	intent := indexOfWrite(f.client.writes, `"pendingMember":"target"`)
	if intent < 0 {
		t.Fatalf("no status patch recording pendingMember=target; writes: %v", f.client.writes)
	}
	hold := indexOfWrite(f.client.writes, `"spec":{"replicas":0}`)
	if hold < 0 {
		t.Fatalf("no member replica write to hold the target at zero; writes: %v", f.client.writes)
	}
	if intent > hold {
		t.Fatalf("swap intent recorded after the replica write it has to survive "+
			"(intent at %d, replicas write at %d); writes: %v", intent, hold, f.client.writes)
	}
	if got := f.pool(t).Status.PendingMember; got != "target" {
		t.Fatalf("status.pendingMember = %q, want target", got)
	}
}

// TestPendingSwapSurvivesHoldAtZero is the state the failing reconcile used to
// misread: the intent was recorded, then the reconciler zeroed the target, so
// every replica count is zero and only status remembers that the slot is being
// handed over. The pool must continue that swap, not resurrect the incumbent.
func TestPendingSwapSurvivesHoldAtZero(t *testing.T) {
	since := metav1.NewTime(time.Now().Add(-30 * time.Second))
	f := newSwapFixture(t, true, "target", &since, false)
	// The hold-at-zero write already happened before this reconcile.
	for _, name := range []string{"resident", "target"} {
		isvc := &inferencev1alpha1.InferenceService{}
		if err := f.client.Get(context.Background(), types.NamespacedName{Name: name, Namespace: "llmpool"}, isvc); err != nil {
			t.Fatalf("get %s: %v", name, err)
		}
		isvc.Spec.Replicas = ptr.To(int32(0))
		if err := f.client.Update(context.Background(), isvc); err != nil {
			t.Fatalf("update %s: %v", name, err)
		}
	}

	f.reconcile(t)

	if got := f.replicas(t, "target"); got != 1 {
		t.Fatalf("target replicas = %d, want 1: a recorded pending swap must resume after the hold", got)
	}
	if got := f.replicas(t, "resident"); got != 0 {
		t.Fatalf("resident replicas = %d, want 0: the swap must not be handed back to the incumbent", got)
	}
}

// TestStalePendingSwapIsAbandoned covers the recovery this change depends on:
// pendingMember now survives a router that gave up or restarted, so a target
// that never becomes Ready would otherwise hold the incumbent drained with
// nobody to serve.
func TestStalePendingSwapIsAbandoned(t *testing.T) {
	since := metav1.NewTime(time.Now().Add(-20 * time.Minute))
	f := newSwapFixture(t, true, "target", &since, false)
	// The target was activated and then released: nothing is loading it.
	isvc := &inferencev1alpha1.InferenceService{}
	if err := f.client.Get(context.Background(), types.NamespacedName{Name: "target", Namespace: "llmpool"}, isvc); err != nil {
		t.Fatalf("get target: %v", err)
	}
	isvc.Spec.Replicas = ptr.To(int32(0))
	if err := f.client.Update(context.Background(), isvc); err != nil {
		t.Fatalf("update target: %v", err)
	}

	f.reconcile(t)

	if got := f.pool(t).Status.PendingMember; got != "" {
		t.Fatalf("status.pendingMember = %q, want empty after the swap budget elapsed", got)
	}
	if got := f.replicas(t, "resident"); got != 1 {
		t.Fatalf("resident replicas = %d, want 1: the slot must return to the resident", got)
	}
}

// TestSetPendingStampsOnlyOnChange keeps the swap budget anchored to the start
// of a swap: a reconciler that runs every three seconds must not restart the
// clock each time, or the pending swap would never expire.
func TestSetPendingStampsOnlyOnChange(t *testing.T) {
	start := time.Now().Add(-time.Minute)
	stamp := metav1.NewTime(start)
	pool := &inferencev1alpha1.ModelPool{
		Status: inferencev1alpha1.ModelPoolStatus{PendingMember: "target", PendingSince: &stamp},
	}

	if changed := setPending(pool, "target", time.Now()); changed {
		t.Fatal("re-recording the same pending member reported a change")
	}
	if !pool.Status.PendingSince.Time.Equal(start) {
		t.Fatalf("pendingSince moved to %v, want it to stay at %v", pool.Status.PendingSince.Time, start)
	}

	if changed := setPending(pool, "other", time.Now()); !changed {
		t.Fatal("a new pending member reported no change")
	}
	if pool.Status.PendingMember != "other" {
		t.Fatalf("pendingMember = %q, want other", pool.Status.PendingMember)
	}

	if changed := setPending(pool, "", time.Now()); !changed {
		t.Fatal("clearing the pending member reported no change")
	}
	if pool.Status.PendingSince != nil {
		t.Fatal("clearing the pending member left the clock behind")
	}
	if changed := setPending(pool, "", time.Now()); changed {
		t.Fatal("clearing an already clear pending member reported a change")
	}
}

// TestSwapBudgetDurationDefaults pins the fallback used when a pool written
// straight through the API carries no budget.
func TestSwapBudgetDurationDefaults(t *testing.T) {
	pool := &inferencev1alpha1.ModelPool{}
	if got := swapBudgetDuration(pool); got != defaultSwapBudget {
		t.Fatalf("swapBudgetDuration = %s, want %s", got, defaultSwapBudget)
	}
	pool.Spec.SwapBudget = &metav1.Duration{Duration: 15 * time.Minute}
	if got := swapBudgetDuration(pool); got != 15*time.Minute {
		t.Fatalf("swapBudgetDuration = %s, want 15m", got)
	}
}

// TestGetPoolPrefersDirectReader keeps the uncached read wired: a stale read of
// status.pendingMember is what loses the swap, so the reconciler must ask the
// API server, not the cache.
func TestGetPoolPrefersDirectReader(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := inferencev1alpha1.AddToScheme(scheme); err != nil {
		t.Fatalf("scheme: %v", err)
	}
	pool := &inferencev1alpha1.ModelPool{
		ObjectMeta: metav1.ObjectMeta{Name: "slot", Namespace: "llmpool"},
		Status:     inferencev1alpha1.ModelPoolStatus{PendingMember: "from-api-server"},
	}
	direct := fake.NewClientBuilder().WithScheme(scheme).WithObjects(pool).Build()
	// The cached client returns a pool with no pending member at all.
	cached := fake.NewClientBuilder().WithScheme(scheme).WithObjects(
		&inferencev1alpha1.ModelPool{ObjectMeta: metav1.ObjectMeta{Name: "slot", Namespace: "llmpool"}},
	).Build()

	r := &ModelPoolReconciler{Client: cached, APIReader: direct}
	got := &inferencev1alpha1.ModelPool{}
	if err := r.getPool(context.Background(), types.NamespacedName{Name: "slot", Namespace: "llmpool"}, got); err != nil {
		t.Fatalf("getPool: %v", err)
	}
	if got.Status.PendingMember != "from-api-server" {
		t.Fatalf("getPool read the cached copy (pendingMember=%q)", got.Status.PendingMember)
	}

	// A missing pool must stay a NotFound so the caller can ignore it.
	r = &ModelPoolReconciler{Client: cached, APIReader: direct}
	err := r.getPool(context.Background(), types.NamespacedName{Name: "absent", Namespace: "llmpool"}, &inferencev1alpha1.ModelPool{})
	if !apierrors.IsNotFound(err) {
		t.Fatalf("getPool on a deleted pool = %v, want NotFound", err)
	}
}
