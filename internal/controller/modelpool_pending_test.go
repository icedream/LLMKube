/*
Copyright 2026.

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
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

func pendingPoolFixture(t *testing.T, pending string, since *metav1.Time) (*ModelPoolReconciler, types.NamespacedName) {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := inferencev1alpha1.AddToScheme(scheme); err != nil {
		t.Fatalf("scheme: %v", err)
	}
	pool := &inferencev1alpha1.ModelPool{
		ObjectMeta: metav1.ObjectMeta{Name: "slot", Namespace: "llmpool"},
		Spec: inferencev1alpha1.ModelPoolSpec{
			SwapBudget: &metav1.Duration{Duration: 15 * time.Minute},
		},
		Status: inferencev1alpha1.ModelPoolStatus{
			ResidentMember: "resident",
			PendingMember:  pending,
			PendingSince:   since,
		},
	}
	base := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(pool).
		WithStatusSubresource(&inferencev1alpha1.ModelPool{}).
		Build()
	return &ModelPoolReconciler{Client: base}, types.NamespacedName{Name: "slot", Namespace: "llmpool"}
}

// A swap whose target never became Ready outlives the router that asked for it,
// so it has to expire or the incumbent stays drained for nothing.
func TestExpireStalePending(t *testing.T) {
	cases := []struct {
		name      string
		since     *metav1.Time
		wantHold  bool
		wantStamp bool
	}{
		{
			name:     "within the budget",
			since:    ptrTime(time.Now().Add(-2 * time.Minute)),
			wantHold: true,
		},
		{
			name:     "past the budget",
			since:    ptrTime(time.Now().Add(-16 * time.Minute)),
			wantHold: false,
		},
		{
			name:      "no clock yet",
			since:     nil,
			wantHold:  true,
			wantStamp: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, key := pendingPoolFixture(t, "target", tc.since)
			pool := &inferencev1alpha1.ModelPool{}
			if err := r.Client.Get(context.Background(), key, pool); err != nil {
				t.Fatalf("get pool: %v", err)
			}
			if err := r.expireStalePending(context.Background(), pool); err != nil {
				t.Fatalf("expireStalePending: %v", err)
			}
			got := &inferencev1alpha1.ModelPool{}
			if err := r.Client.Get(context.Background(), key, got); err != nil {
				t.Fatalf("re-read pool: %v", err)
			}
			switch {
			case tc.wantHold && got.Status.PendingMember != "target":
				t.Errorf("pendingMember = %q, want it held", got.Status.PendingMember)
			case !tc.wantHold && got.Status.PendingMember != "":
				t.Errorf("pendingMember = %q, want it abandoned", got.Status.PendingMember)
			}
			if tc.wantHold && got.Status.PendingSince == nil {
				t.Error("pendingSince is unset; the clock has to start somewhere")
			}
			if !tc.wantHold && got.Status.PendingSince != nil {
				t.Error("pendingSince survived an abandoned swap")
			}
		})
	}
}

// The resident is not a swap, so its own pending marker never expires.
func TestExpireStalePendingIgnoresResident(t *testing.T) {
	r, key := pendingPoolFixture(t, "resident", ptrTime(time.Now().Add(-time.Hour)))
	pool := &inferencev1alpha1.ModelPool{}
	if err := r.Client.Get(context.Background(), key, pool); err != nil {
		t.Fatalf("get pool: %v", err)
	}
	stamp := pool.Status.PendingSince
	if err := r.expireStalePending(context.Background(), pool); err != nil {
		t.Fatalf("expireStalePending: %v", err)
	}
	if pool.Status.PendingMember != "resident" || pool.Status.PendingSince != stamp {
		t.Errorf("resident marker changed: member %q, clock %v", pool.Status.PendingMember, pool.Status.PendingSince)
	}
}

// The clock measures one swap, so re-recording the same owner must not restart
// it, or the pending swap would never reach its budget. metav1.Time round-trips
// at second precision through the API server.
func TestRecordPendingOwnerKeepsClock(t *testing.T) {
	since := metav1.NewTime(time.Now().Add(-5 * time.Minute).Truncate(time.Second))
	r, key := pendingPoolFixture(t, "target", &since)
	pool := &inferencev1alpha1.ModelPool{}
	if err := r.Client.Get(context.Background(), key, pool); err != nil {
		t.Fatalf("get pool: %v", err)
	}
	if err := r.recordPendingOwner(context.Background(), pool, "target"); err != nil {
		t.Fatalf("recordPendingOwner: %v", err)
	}
	if pool.Status.PendingSince == nil || !pool.Status.PendingSince.Time.Equal(since.Time) {
		t.Errorf("pendingSince = %v, want it left at %v", pool.Status.PendingSince, since.Time)
	}
}

func TestSwapBudgetDurationDefaults(t *testing.T) {
	pool := &inferencev1alpha1.ModelPool{}
	if got := swapBudgetDuration(pool); got != defaultSwapBudget {
		t.Errorf("swapBudgetDuration = %s, want %s", got, defaultSwapBudget)
	}
	pool.Spec.SwapBudget = &metav1.Duration{Duration: 15 * time.Minute}
	if got := swapBudgetDuration(pool); got != 15*time.Minute {
		t.Errorf("swapBudgetDuration = %s, want 15m", got)
	}
}

func ptrTime(t time.Time) *metav1.Time {
	stamp := metav1.NewTime(t)
	return &stamp
}
