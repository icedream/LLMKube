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
	"fmt"
	"net/http"
	"sort"
	"time"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	logf "sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	llmkubemetrics "github.com/defilantech/llmkube/internal/metrics"
)

// modelPoolSwapRequeue is how long the reconciler waits before re-checking a
// pool that is mid-swap (draining an incumbent before loading the target). The
// member InferenceService watch also re-triggers reconciliation when a drained
// member reaches Stopped, so this is a backstop, not the primary signal.
const modelPoolSwapRequeue = 3 * time.Second

// modelPoolReclaimPoll bounds how often the reclaim policy re-probes the
// resident member's idle state. A request completing does not change the member
// InferenceService or its Pods, so neither watch fires when a busy resident goes
// idle; the reconciler must poll to notice it. Capped low enough that reclaim
// fires promptly after reclaimAfter elapses, high enough not to hammer /slots.
const modelPoolReclaimPoll = 30 * time.Second

// defaultReclaimAfter is used when SwapPolicy is "reclaim" but spec.reclaimAfter
// is unset (the CRD default also supplies 300s; this guards direct API writes
// and unit construction).
const defaultReclaimAfter = 300 * time.Second

// ModelPoolReconciler enforces the exclusive-slot invariant for a ModelPool:
// at most one member InferenceService is resident (Ready) at a time, and the
// incumbent is fully drained and unloaded (VRAM freed) before the next member
// loads. The router-proxy commits a swap decision by scaling a member's
// spec.replicas to 1; this reconciler makes that member the sole slot owner.
//
// Drain-before-unload reuses the same /slots idleness contract as the
// InferenceService rollout drain (#1088): a busy incumbent is never scaled down,
// and an idle check that cannot establish idleness fails closed (incumbent stays
// resident). For a member that reports Ready, a refused probe is not ambiguity:
// it is decided together with the member's Pod state, so a member that is
// terminating, has no running container, or has a single Pod no longer listening
// is drained instead of holding the slot. A member that does not report Ready is
// not probed at all. Unlike a rollout, there is no idleTimeout force branch: the
// reconciler never force-unloads a resident member on a timer. The bound on a
// waiting request is the router's hold budget (503 + Retry-After), not a
// controller-side force.
type ModelPoolReconciler struct {
	client.Client
	Scheme     *runtime.Scheme
	Recorder   events.EventRecorder
	HTTPClient *http.Client

	// RolloutIdleBaseURL overrides the member /slots base URL. Used in tests to
	// point the idle check at an httptest server; empty in production (the URL
	// is derived from the member Service).
	RolloutIdleBaseURL string

	// IdleCheck, when set, replaces the /slots HTTP probe. Tests inject a fake
	// keyed by member name so swap ordering is deterministic without a live
	// llama-server. Nil in production (the real /slots probe is used).
	IdleCheck func(ctx context.Context, isvc *inferencev1alpha1.InferenceService) (bool, error)

	// APIReader reads straight from the API server instead of the informer
	// cache. The reconciler decides a swap from status.pendingMember, and a
	// stale read of that field is not a nuisance here but a lost swap: a
	// reconcile triggered by this reconciler's own replica write can run before
	// the status write that recorded the intent reaches the cache, read no
	// pending member and no activation (both replica counts are already zero),
	// and hand the slot back to the incumbent. Set from mgr.GetAPIReader(); nil
	// in tests, which then falls back to the cached client.
	APIReader client.Reader
}

// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=modelpools,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=modelpools/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=modelpools/finalizers,verbs=update
// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=inferenceservices,verbs=get;list;watch;update;patch
// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=inferenceservices/status,verbs=get
// +kubebuilder:rbac:groups=inference.llmkube.dev,resources=models,verbs=get;list;watch

func (r *ModelPoolReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	pool := &inferencev1alpha1.ModelPool{}
	if err := r.getPool(ctx, req.NamespacedName, pool); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// A pending swap whose target never became Ready is abandoned before the
	// owner is resolved, so the slot returns to the resident instead of the pool
	// staying cold for a caller that is no longer there. See expireStalePending.
	if err := r.expireStalePending(ctx, pool); err != nil {
		if apierrors.IsConflict(err) {
			//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
			return ctrl.Result{Requeue: true}, nil
		}
		return ctrl.Result{}, err
	}

	// Resolve every member InferenceService. A missing reference is a spec
	// error the operator must fix; the pool is Degraded until then and the
	// reconciler makes no replica changes (it will not scale-to-zero a live
	// member just because a sibling reference is broken).
	members, missing, err := r.resolveMembers(ctx, pool)
	if err != nil {
		return ctrl.Result{}, err
	}
	if len(missing) > 0 {
		return r.markDegraded(ctx, pool, members, missing)
	}

	// Metal members have no device-plugin GPU gating, so the metal-agent (not
	// this reconciler) would have to enforce unload-before-load. That is a
	// follow-up; v1 is k8s-GPU-only. Detect metal-backed members and refuse to
	// manage the pool rather than silently risk two-resident on a Mac host.
	if metalMembers, err := r.metalMembers(ctx, pool, members); err != nil {
		return ctrl.Result{}, err
	} else if len(metalMembers) > 0 {
		return r.markMetalUnsupported(ctx, pool, members, metalMembers)
	}

	owner := resolveSlotOwner(pool, members)

	// Capture the status baseline before applyReclaimOwner mutates
	// status.ResidentIdleSince. updateStatus patches with MergeFrom against this
	// baseline; taken after the mutation it would diff the idle clock away, so
	// the clock would never persist and the reclaim would never fire. The
	// baseline is refreshed after each intermediate status write below so a
	// later patch never carries a resourceVersion the server has moved past.
	statusBefore := pool.DeepCopy()

	// Reclaim policy: once the resident non-default member has been idle for
	// spec.reclaimAfter, return the slot to spec.default. This overrides the
	// desired owner and then rides the ordinary drain-and-swap machinery below
	// (the idle resident is drained like any displaced incumbent). reclaimRequeue
	// keeps the reconciler polling idle state, which no InferenceService or Pod
	// event would otherwise surface.
	owner, reclaimRequeue := r.applyReclaimOwner(ctx, pool, members, owner)

	// Commit the swap intent to status BEFORE any member's spec.replicas is
	// written. Both writes are watch events, so the order decides the outcome:
	// written the other way round, the reconcile triggered by the replica write
	// can read a status without the pending member, find no activation either
	// (this reconciler has just held the target at zero), and re-activate the
	// incumbent underneath a swap that is still in flight. What that costs is a
	// target Pod deleted a second after it was created, before the scheduler's
	// retry can admit it, and a router holding requests for its whole swap
	// budget against a swap this reconciler already cancelled.
	if patched, err := r.recordSwapIntent(ctx, pool, statusBefore, owner, members[owner]); err != nil {
		if apierrors.IsConflict(err) {
			//nolint:staticcheck // SA1019: the requeue is rate-limited; a conflict means somebody moved the pool, so a fresh read is the fix.
			return ctrl.Result{Requeue: true}, nil
		}
		return ctrl.Result{}, err
	} else if patched {
		statusBefore = pool.DeepCopy()
	}

	// Drain every non-owner. A non-owner that reports Ready could still be
	// serving, so it is the incumbent being displaced: idle-gate it through
	// memberIdleVerdict, which asks the shared /slots probe first and reads the
	// member's Pods only when the probe is refused, so an in-flight request
	// finishes before its VRAM is freed. A member that does not report Ready is
	// not serving at all (llama.cpp answers 503 on every path while it loads,
	// and a terminated one has no listener), so probing it could only establish
	// nothing and would hold the incumbent. A busy incumbent, or one whose
	// idleness cannot be established, is NEVER scaled down (fail-closed, no
	// force-unload); the swap simply defers.
	//
	// othersClear tracks whether every non-owner has fully released the GPU. It
	// gates on the incumbent's Pods being *gone*, not merely on the Stopped
	// phase: on a unified-memory node the device plugin frees the gpu:1 resource
	// when the Pod terminates, but the actual allocation is only released when
	// the incumbent's process exits. Gating the owner's start on Pod
	// termination (below) closes the reclaim-lag window where the scheduler
	// could otherwise admit the owner before the incumbent's process is gone and
	// briefly co-reside (OOM).
	deferReason, othersClear, conflict, err := r.drainNonOwners(ctx, pool, members, owner)
	if err != nil {
		return ctrl.Result{}, err
	}
	if conflict {
		//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
		return ctrl.Result{Requeue: true}, nil
	}

	// The owner is held at zero replicas until every incumbent's Pods are gone.
	// Only then is it scaled to one, so its Pod cannot start before the
	// incumbent's process (and its allocation) is released. This is a
	// controller-side gate rather than pure scheduler delegation, because on a
	// unified-memory node the device plugin can admit the owner in the
	// reclaim-lag window between the incumbent Pod terminating and its process
	// exiting.
	swapping := deferReason != ""
	if owner != "" {
		desired := int32(0)
		if othersClear {
			desired = 1
		} else {
			swapping = true
		}
		if err := r.ensureReplicas(ctx, members[owner], desired); err != nil {
			if apierrors.IsConflict(err) {
				//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
				return ctrl.Result{Requeue: true}, nil
			}
			return ctrl.Result{}, err
		}
		if !memberReady(members[owner]) {
			swapping = true
		}
	}

	result := ctrl.Result{}
	if swapping || (owner != "" && !memberReady(members[owner])) {
		result.RequeueAfter = modelPoolSwapRequeue
	}
	// The reclaim poll is a low-frequency heartbeat; the swap requeue (when a
	// swap is in flight) is shorter and wins.
	if reclaimRequeue > 0 && (result.RequeueAfter == 0 || reclaimRequeue < result.RequeueAfter) {
		result.RequeueAfter = reclaimRequeue
	}
	if err := r.updateStatus(ctx, pool, statusBefore, members, owner, swapping, deferReason); err != nil {
		if apierrors.IsConflict(err) {
			//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
			return ctrl.Result{Requeue: true}, nil
		}
		log.Error(err, "update ModelPool status")
		return ctrl.Result{}, err
	}
	return result, nil
}

// drainNonOwners scales every member other than owner to zero and reports
// whether their GPU allocations are fully released. deferReason is empty when
// nothing held the drain back; conflict reports a member write that lost the
// optimistic lock, which the caller answers with a fresh read rather than
// draining a member the router had just asked for.
func (r *ModelPoolReconciler) drainNonOwners(
	ctx context.Context,
	pool *inferencev1alpha1.ModelPool,
	members map[string]*inferencev1alpha1.InferenceService,
	owner string,
) (deferReason string, othersClear bool, conflict bool, err error) {
	log := logf.FromContext(ctx)
	othersClear = true

	for _, name := range memberNames(pool) {
		if name == owner {
			continue
		}
		isvc, ok := members[name]
		if !ok {
			continue
		}
		// One Pod list answers both questions below: a Terminating Pod counts as
		// present for othersClear (its allocation is not released yet) and is
		// not serving for the verdict.
		pods, perr := r.memberPods(ctx, isvc)
		if perr != nil {
			return "", false, false, perr
		}
		if memberReady(isvc) {
			switch r.memberIdleVerdict(ctx, isvc, pods) {
			case idleVerdictIdle:
			case idleVerdictBusy:
				// Busy: let the in-flight request finish; do not unload.
				deferReason = inferencev1alpha1.ReasonPodsBusy
				othersClear = false
				continue
			default:
				// Fail closed: keep the incumbent resident.
				log.Info("member idleness unestablished; deferring swap", "member", name)
				deferReason = inferencev1alpha1.ReasonIdleCheckFailed
				othersClear = false
				continue
			}
		}
		if err := r.ensureReplicas(ctx, isvc, 0); err != nil {
			if apierrors.IsConflict(err) {
				// A member changed under this reconcile, most often the router
				// activating it for a request. Start over with a fresh read
				// instead of draining a member that was just asked for.
				return deferReason, false, true, nil
			}
			return "", false, false, err
		}
		if len(pods) > 0 {
			// Incumbent scaled to zero but its Pods (and the GPU/unified-memory
			// allocation) are not yet released; the owner must wait so the two
			// never co-reside.
			othersClear = false
		}
	}
	return deferReason, othersClear, false, nil
}

// getPool reads the ModelPool through the direct (uncached) reader when one is
// configured. See the APIReader field for why this object, unlike the members,
// must not come from the informer cache.
func (r *ModelPoolReconciler) getPool(ctx context.Context, key types.NamespacedName, pool *inferencev1alpha1.ModelPool) error {
	if r.APIReader != nil {
		return r.APIReader.Get(ctx, key, pool)
	}
	return r.Get(ctx, key, pool)
}

const (
	// defaultSwapBudget mirrors the CRD default for spec.swapBudget and guards a
	// pool written directly through the API with the field unset.
	defaultSwapBudget = 300 * time.Second

	// swapBudgetGrace is added to spec.swapBudget before a pending swap is
	// abandoned. The router gives up on that same budget and then scales the
	// target back down, so the reconciler must not reclaim the slot at the very
	// instant a load could still complete.
	swapBudgetGrace = 30 * time.Second
)

// swapBudgetDuration is spec.swapBudget, or defaultSwapBudget when unset.
func swapBudgetDuration(pool *inferencev1alpha1.ModelPool) time.Duration {
	if pool.Spec.SwapBudget != nil && pool.Spec.SwapBudget.Duration > 0 {
		return pool.Spec.SwapBudget.Duration
	}
	return defaultSwapBudget
}

// setPending records member as the pool's in-progress swap target. A new target
// starts a fresh status.pendingSince clock; re-recording the target that is
// already pending leaves the clock alone, so the swap budget is measured from
// the start of the swap rather than from the latest reconcile. An empty member
// clears both fields. It reports whether status changed.
func setPending(pool *inferencev1alpha1.ModelPool, member string, now time.Time) bool {
	if member == "" {
		if pool.Status.PendingMember == "" && pool.Status.PendingSince == nil {
			return false
		}
		pool.Status.PendingMember = ""
		pool.Status.PendingSince = nil
		return true
	}
	if pool.Status.PendingMember == member && pool.Status.PendingSince != nil {
		return false
	}
	stamp := metav1.NewTime(now)
	pool.Status.PendingMember = member
	pool.Status.PendingSince = &stamp
	return true
}

// recordSwapIntent commits the swap decision to the pool's status and reports
// whether it patched. It runs before the reconciler writes any member's
// spec.replicas, so the intent is already on the server when the reconcile
// those replica writes trigger arrives: pendingMember is then the durable
// signal that the slot is being handed to the target, independent of replica
// counts this reconciler itself zeroes while the incumbent drains.
func (r *ModelPoolReconciler) recordSwapIntent(
	ctx context.Context,
	pool *inferencev1alpha1.ModelPool,
	before *inferencev1alpha1.ModelPool,
	owner string,
	isvc *inferencev1alpha1.InferenceService,
) (bool, error) {
	pending := ""
	if owner != "" && !memberReady(isvc) {
		pending = owner
	}
	if !setPending(pool, pending, time.Now()) {
		return false, nil
	}
	if pending != "" {
		pool.Status.Phase = inferencev1alpha1.ModelPoolPhaseSwapping
	}
	return true, r.Status().Patch(ctx, pool, client.MergeFrom(before))
}

// expireStalePending abandons a pending swap that has not produced a Ready
// member within spec.swapBudget plus swapBudgetGrace. The pending member
// outlives the client that asked for it: a router restart or a router that gave
// up at its own deadline leaves no caller behind, and the router scales the
// target back down while the reconciler would keep trying to load it. Without
// this bound a member that can never become Ready would hold the incumbent
// drained with nobody to serve. Clearing the pending hands the slot back to the
// resident through the ordinary path on the next reconcile.
func (r *ModelPoolReconciler) expireStalePending(ctx context.Context, pool *inferencev1alpha1.ModelPool) error {
	pending := pool.Status.PendingMember
	if pending == "" || pending == pool.Status.ResidentMember {
		return nil
	}
	now := time.Now()
	budget := swapBudgetDuration(pool) + swapBudgetGrace

	since := pool.Status.PendingSince
	if since == nil {
		// Recorded by a version that did not stamp the clock: start it now rather
		// than leaving the pending unbounded.
		before := pool.DeepCopy()
		stamp := metav1.NewTime(now)
		pool.Status.PendingSince = &stamp
		return r.Status().Patch(ctx, pool, client.MergeFrom(before))
	}
	if now.Sub(since.Time) < budget {
		return nil
	}

	log := logf.FromContext(ctx)
	log.Info("abandoning pending pool swap: no Ready target within the swap budget",
		"pool", pool.Name, "pending", pending, "pendingSince", since.Time, "budget", budget.String())
	before := pool.DeepCopy()
	pool.Status.PendingMember = ""
	pool.Status.PendingSince = nil
	return r.Status().Patch(ctx, pool, client.MergeFrom(before))
}

// resolveMembers loads the member InferenceServices, returning the resolved set
// keyed by name and the list of member names whose reference does not resolve.
func (r *ModelPoolReconciler) resolveMembers(ctx context.Context, pool *inferencev1alpha1.ModelPool) (map[string]*inferencev1alpha1.InferenceService, []string, error) {
	members := make(map[string]*inferencev1alpha1.InferenceService, len(pool.Spec.Members))
	var missing []string
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		if name == "" {
			continue
		}
		isvc := &inferencev1alpha1.InferenceService{}
		err := r.Get(ctx, types.NamespacedName{Namespace: pool.Namespace, Name: name}, isvc)
		switch {
		case apierrors.IsNotFound(err):
			missing = append(missing, name)
		case err != nil:
			return nil, nil, err
		default:
			members[name] = isvc
		}
	}
	return members, missing, nil
}

// resolveSlotOwner decides which member should own the shared GPU slot. The
// anti-thrash policy (coalesce until the incumbent is idle) lives in the
// router-proxy, which commits a flip by scaling its chosen member's
// spec.replicas to 1. This reconciler treats a scaled-up member that is not the
// current resident as a fresh activation and makes it the desired owner.
//
// Ownership cannot be inferred from replica counts alone: during a swap the
// reconciler holds the incoming owner at replicas 0 (until the incumbent's Pods
// are gone), which would erase the activation signal. The in-progress owner is
// therefore remembered in status.PendingMember and honored here even while it is
// held at zero, so a deferred swap does not revert to the incumbent.
//
// A member parked by spec.suspend is never a candidate in any branch: it can
// never report Ready, so selecting one would leave the swap unfinished forever.
func resolveSlotOwner(pool *inferencev1alpha1.ModelPool, members map[string]*inferencev1alpha1.InferenceService) string {
	resident := pool.Status.ResidentMember
	pending := pool.Status.PendingMember

	// A recorded resident that no longer resolves, or that is suspended, cannot
	// hold the slot, so treat it as absent: keeping it would make this function
	// return the stale resident and shadow the spec.default fallback below. The
	// recorded value itself is left for updateStatus, which clears it when the
	// pool goes cold and overwrites it once the new owner is Ready.
	if isvc, ok := members[resident]; resident != "" && (!ok || memberSuspended(isvc)) {
		resident = ""
	}

	// requested = members currently scaled up, in declaration order. A suspended
	// member is skipped even if it still carries replicas: its own controller
	// keeps the workload at zero, so spec.replicas here is not an activation.
	var requested []string
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		if isvc, ok := members[name]; ok && replicasOf(isvc) >= 1 && !memberSuspended(isvc) {
			requested = append(requested, name)
		}
	}
	// newly = scaled-up members other than the current resident: a fresh proxy
	// activation that wants the slot.
	var newly []string
	for _, name := range requested {
		if name != resident {
			newly = append(newly, name)
		}
	}

	if resident == "" {
		// Cold pool (no member has become resident yet).
		// Continue an in-progress swap first, then honor a fresh activation,
		// then spec.default, then declaration order, else stay cold.
		if pending != "" {
			if isvc, ok := members[pending]; ok && !memberSuspended(isvc) {
				return pending
			}
		}
		if len(requested) == 0 {
			if def := pool.Spec.Default; def != "" {
				if isvc, ok := members[def]; ok && !memberSuspended(isvc) {
					return def
				}
			}
			return ""
		}
		if def := pool.Spec.Default; def != "" {
			// requested is already filtered to members that resolve and are not
			// suspended, so a default found in it is a valid owner.
			for _, name := range requested {
				if name == def {
					return def
				}
			}
		}
		return requested[0]
	}

	// Warm pool with a recorded resident.
	if len(newly) > 0 {
		// A fresh activation supersedes. Prefer the in-progress pending swap
		// when it is still among the scaled-up members, else the first newly
		// activated member. Both candidates come from newly, which never holds a
		// suspended member.
		if pending != "" {
			for _, name := range newly {
				if name == pending {
					return pending
				}
			}
		}
		return newly[0]
	}
	// No fresh activation. Continue an in-progress swap (the pending owner is
	// held at zero during the incumbent drain), else keep the resident. A
	// suspended pending owner is dropped here, which lets the incumbent keep the
	// slot instead of being drained for a member that cannot load.
	if pending != "" {
		if isvc, ok := members[pending]; ok && !memberSuspended(isvc) {
			return pending
		}
	}
	return resident
}

// applyReclaimOwner implements the "reclaim" swap policy. When a non-default
// member has held the slot and been continuously idle for spec.reclaimAfter, it
// overrides owner with spec.default so the ordinary drain-and-swap machinery
// returns the slot to the background model. It returns the (possibly overridden)
// owner and a requeue interval that keeps the reconciler polling idle state
// while a non-default member is resident (no watch fires on a busy->idle
// transition). Idle-probe failure is fail-closed: the clock holds its value and
// the slot is not reclaimed on that poll. The idle clock lives in
// status.ResidentIdleSince, which updateStatus persists untouched; it
// self-clears once the default is resident.
func (r *ModelPoolReconciler) applyReclaimOwner(
	ctx context.Context,
	pool *inferencev1alpha1.ModelPool,
	members map[string]*inferencev1alpha1.InferenceService,
	owner string,
) (string, time.Duration) {
	log := logf.FromContext(ctx)

	def := pool.Spec.Default
	if pool.Spec.SwapPolicy != inferencev1alpha1.ModelPoolSwapPolicyReclaim || def == "" {
		pool.Status.ResidentIdleSince = nil
		return owner, 0
	}

	// Reclaim only applies to a pool that is settled on a non-default resident:
	// resolveSlotOwner returned that same resident (no cross-model activation is
	// already redirecting the slot), the resident is Ready, and spec.default is
	// still a member to reclaim to. Any other shape means a real swap is already
	// in motion or there is nothing to reclaim.
	resident := pool.Status.ResidentMember
	if owner == "" || owner != resident || resident == def {
		pool.Status.ResidentIdleSince = nil
		return owner, 0
	}
	residentISVC, ok := members[resident]
	if !ok || !memberReady(residentISVC) {
		pool.Status.ResidentIdleSince = nil
		return owner, 0
	}
	if _, ok := members[def]; !ok {
		pool.Status.ResidentIdleSince = nil
		return owner, 0
	}

	idle, err := r.memberIdle(ctx, residentISVC)
	if err != nil {
		// Fail closed: an unestablished idle state never reclaims. The clock is
		// held rather than reset because this returns before the elapsed check,
		// so a reclaim still only fires on a reconcile whose probe answered
		// idle, and the drain that follows probes again before unloading.
		log.Info("reclaim idle check failed; holding idle clock", "member", resident, "error", err)
		return owner, modelPoolReclaimPoll
	}
	if !idle {
		// Busy: a request is in flight. Reset the clock and keep polling so the
		// next busy->idle transition is noticed (no watch fires for it).
		pool.Status.ResidentIdleSince = nil
		return owner, modelPoolReclaimPoll
	}

	reclaimAfter := reclaimAfterDuration(pool)
	now := time.Now()
	if pool.Status.ResidentIdleSince == nil {
		t := metav1.NewTime(now)
		pool.Status.ResidentIdleSince = &t
		return owner, pollWithin(reclaimAfter)
	}
	if elapsed := now.Sub(pool.Status.ResidentIdleSince.Time); elapsed >= reclaimAfter {
		log.Info("reclaiming pool slot to default after idle",
			"pool", pool.Name, "from", resident, "to", def, "idleFor", elapsed.String())
		llmkubemetrics.ModelPoolReclaimsTotal.WithLabelValues(pool.Namespace, pool.Name, resident, def).Inc()
		// Leave ResidentIdleSince set; it clears on the next reconcile once the
		// default is resident (owner == resident == def branch above).
		return def, 0
	}
	return owner, pollWithin(reclaimAfter)
}

// pollWithin returns how long to wait before re-checking a running idle clock:
// the shorter of the reclaim window and the poll cap, so a small reclaimAfter
// still fires promptly while a large one polls at a steady cadence.
func pollWithin(reclaimAfter time.Duration) time.Duration {
	if reclaimAfter < modelPoolReclaimPoll {
		return reclaimAfter
	}
	return modelPoolReclaimPoll
}

// reclaimAfterDuration is spec.reclaimAfter, or defaultReclaimAfter when unset
// or non-positive.
func reclaimAfterDuration(pool *inferencev1alpha1.ModelPool) time.Duration {
	if pool.Spec.ReclaimAfter != nil && pool.Spec.ReclaimAfter.Duration > 0 {
		return pool.Spec.ReclaimAfter.Duration
	}
	return defaultReclaimAfter
}

// ensureReplicas patches the member InferenceService's spec.replicas when it
// differs from the desired value. The reconciler is the sole owner of a pooled
// member's replica count; the proxy's scale-up is only the activation trigger.
func (r *ModelPoolReconciler) ensureReplicas(ctx context.Context, isvc *inferencev1alpha1.InferenceService, desired int32) error {
	if replicasOf(isvc) == desired {
		return nil
	}
	patched := isvc.DeepCopy()
	patched.Spec.Replicas = ptr.To(desired)
	// spec.replicas has two writers: this reconciler, which holds members at
	// zero or one, and the router's activator, which scales a member up when a
	// request asks for it. Diffing against the cached read without a
	// resourceVersion makes this an unconditional write of the value read at the
	// top of the reconcile, so an activation that lands in between is erased and
	// the swap never starts while the router waits out its activation budget.
	// The optimistic lock turns that case into a conflict, which the caller
	// retries against a fresh read.
	return r.Patch(ctx, patched, client.MergeFromWithOptions(isvc, client.MergeFromWithOptimisticLock{}))
}

// memberNames returns the pool's member names in declaration order, giving the
// drain loop a deterministic iteration (map order is not stable).
func memberNames(pool *inferencev1alpha1.ModelPool) []string {
	names := make([]string, 0, len(pool.Spec.Members))
	for _, m := range pool.Spec.Members {
		names = append(names, m.InferenceServiceRef.Name)
	}
	return names
}

// memberIdle reports whether a serving member has no in-flight requests, using
// the same runtime idle-probe abstraction (IdleDetector) as the InferenceService
// rollout drain. A test hook (IdleCheck) overrides the probe; otherwise the
// member's backend probe polls its Service URL. Any error is returned so the
// caller fails closed (keeps the incumbent resident) rather than force-unloading
// a possibly-busy model.
func (r *ModelPoolReconciler) memberIdle(ctx context.Context, isvc *inferencev1alpha1.InferenceService) (bool, error) {
	if r.IdleCheck != nil {
		return r.IdleCheck(ctx, isvc)
	}
	backend := resolveBackend(isvc)
	detector, ok := backend.(IdleDetector)
	if !ok {
		return false, errIdleUnsupported
	}
	baseURL := r.RolloutIdleBaseURL
	if baseURL == "" {
		port := int32(8080)
		if isvc.Spec.Endpoint != nil && isvc.Spec.Endpoint.Port > 0 {
			port = isvc.Spec.Endpoint.Port
		} else if isvc.Spec.ContainerPort != nil {
			port = *isvc.Spec.ContainerPort
		}
		baseURL = fmt.Sprintf("http://%s.%s.svc.cluster.local:%d", sanitizeDNSName(isvc.Name), isvc.Namespace, port)
	}
	// HTTPClient is optional on the struct and is not wired at any construction
	// site, so it is nil in the running operator. Passing nil straight through
	// panics inside net/http.(*Client).do the first time a swap needs an idle
	// check, which takes the whole reconcile down and wedges the pool in
	// Swapping: every request against it then burns the full swapBudget and
	// returns 503.
	//
	// It also defeats the fail-closed contract this function documents. The
	// probe cannot defer a swap if it panics before it can return an error.
	//
	// Same guard the rollout drain already uses (drain_before_rollout.go), and
	// the same default timeout, so both users of this probe behave alike.
	httpClient := r.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 5 * time.Second}
	}
	return detector.IdleProbe(isvc, httpClient)(ctx, baseURL)
}

// metalMembers returns the names of members whose referenced Model targets a
// metal accelerator. Metal hosts have no device-plugin GPU gating, so v1 refuses
// to manage such pools (see markMetalUnsupported).
func (r *ModelPoolReconciler) metalMembers(ctx context.Context, pool *inferencev1alpha1.ModelPool, members map[string]*inferencev1alpha1.InferenceService) ([]string, error) {
	var metal []string
	for _, name := range memberNames(pool) {
		isvc, ok := members[name]
		if !ok || isvc.Spec.ModelRef == "" {
			continue
		}
		model := &inferencev1alpha1.Model{}
		err := r.Get(ctx, types.NamespacedName{Namespace: pool.Namespace, Name: isvc.Spec.ModelRef}, model)
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if model.Spec.Hardware != nil && model.Spec.Hardware.Accelerator == acceleratorMetal {
			metal = append(metal, name)
		}
	}
	sort.Strings(metal)
	return metal, nil
}

// markMetalUnsupported reports a pool as unmanageable because one or more members
// are metal-backed. The reconciler makes no replica changes in this state, so it
// cannot cause a two-resident situation on a host it cannot GPU-gate.
func (r *ModelPoolReconciler) markMetalUnsupported(ctx context.Context, pool *inferencev1alpha1.ModelPool, members map[string]*inferencev1alpha1.InferenceService, metal []string) (ctrl.Result, error) {
	before := pool.DeepCopy()

	memberStatuses := make([]inferencev1alpha1.ModelPoolMemberStatus, 0, len(pool.Spec.Members))
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		ms := inferencev1alpha1.ModelPoolMemberStatus{Name: name}
		if isvc, ok := members[name]; ok {
			ms.Phase = isvc.Status.Phase
		}
		memberStatuses = append(memberStatuses, ms)
	}
	pool.Status.Members = memberStatuses
	pool.Status.Phase = inferencev1alpha1.ModelPoolPhaseDegraded
	pool.Status.ObservedGeneration = pool.Generation

	apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
		Type:               inferencev1alpha1.ConditionModelPoolMetalSupported,
		Status:             metav1.ConditionFalse,
		Reason:             "MetalMembersUnsupported",
		Message:            fmt.Sprintf("Metal-backed members are not supported in v1 (k8s GPU gating only): %v", metal),
		ObservedGeneration: pool.Generation,
	})

	if apiequality.Semantic.DeepEqual(before.Status, pool.Status) {
		return ctrl.Result{}, nil
	}
	if err := r.Status().Patch(ctx, pool, client.MergeFrom(before)); err != nil {
		if apierrors.IsConflict(err) {
			//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
			return ctrl.Result{Requeue: true}, nil
		}
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

// updateStatus patches the pool's status with MergeFrom(before). The caller
// must capture before BEFORE applyReclaimOwner runs: applyReclaimOwner mutates
// status.ResidentIdleSince, and a baseline taken after that mutation diffs the
// idle clock out of the patch, so it never persists and the reclaim never fires
// (the clock resets every reconcile). See the Reconcile call site.
func (r *ModelPoolReconciler) updateStatus(ctx context.Context, pool, before *inferencev1alpha1.ModelPool, members map[string]*inferencev1alpha1.InferenceService, owner string, swapping bool, deferReason string) error {
	memberStatuses := make([]inferencev1alpha1.ModelPoolMemberStatus, 0, len(pool.Spec.Members))
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		ms := inferencev1alpha1.ModelPoolMemberStatus{Name: name}
		if isvc, ok := members[name]; ok {
			ms.Phase = isvc.Status.Phase
			ms.Resident = name == owner && memberReady(isvc)
		}
		memberStatuses = append(memberStatuses, ms)
	}
	pool.Status.Members = memberStatuses

	ownerReady := owner != "" && memberReady(members[owner])
	pending := ""
	if owner != "" && !ownerReady {
		pending = owner
	}
	switch {
	case ownerReady:
		pool.Status.Phase = inferencev1alpha1.ModelPoolPhaseReady
		pool.Status.ResidentMember = owner
	case owner != "":
		if swapping {
			pool.Status.Phase = inferencev1alpha1.ModelPoolPhaseSwapping
		} else {
			pool.Status.Phase = inferencev1alpha1.ModelPoolPhasePending
		}
	default:
		pool.Status.Phase = inferencev1alpha1.ModelPoolPhasePending
		pool.Status.ResidentMember = ""
	}
	setPending(pool, pending, time.Now())

	slotStatus := metav1.ConditionFalse
	slotReason := "Swapping"
	slotMsg := "No member resident yet"
	if ownerReady {
		slotStatus = metav1.ConditionTrue
		slotReason = "Resident"
		slotMsg = fmt.Sprintf("Member %q owns the shared GPU slot", owner)
	}
	apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
		Type:               inferencev1alpha1.ConditionModelPoolSlotAllocated,
		Status:             slotStatus,
		Reason:             slotReason,
		Message:            slotMsg,
		ObservedGeneration: pool.Generation,
	})
	apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
		Type:               inferencev1alpha1.ConditionModelPoolMembersValid,
		Status:             metav1.ConditionTrue,
		Reason:             "AllResolved",
		Message:            "All member references resolve",
		ObservedGeneration: pool.Generation,
	})

	// SwapDeferred surfaces a held swap: the incumbent is still serving
	// (PodsBusy) or its idleness cannot be established (IdleCheckFailed). There
	// is no force-unload timeout, so this stays True until the incumbent is
	// genuinely idle.
	if deferReason != "" {
		msg := "Swap deferred: incumbent still serving in-flight requests"
		if deferReason == inferencev1alpha1.ReasonIdleCheckFailed {
			msg = "Swap deferred: incumbent idleness could not be established (fail-closed)"
		}
		apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
			Type:               inferencev1alpha1.ConditionModelPoolSwapDeferred,
			Status:             metav1.ConditionTrue,
			Reason:             deferReason,
			Message:            msg,
			ObservedGeneration: pool.Generation,
		})
	} else {
		apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
			Type:               inferencev1alpha1.ConditionModelPoolSwapDeferred,
			Status:             metav1.ConditionFalse,
			Reason:             "NotDeferred",
			Message:            "No swap is being deferred",
			ObservedGeneration: pool.Generation,
		})
	}

	// A managed (non-metal) pool always reports MetalSupported=True; the
	// metal-unsupported path is handled separately in markMetalUnsupported.
	apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
		Type:               inferencev1alpha1.ConditionModelPoolMetalSupported,
		Status:             metav1.ConditionTrue,
		Reason:             "KubernetesGPU",
		Message:            "All members are k8s GPU-gated",
		ObservedGeneration: pool.Generation,
	})

	pool.Status.ObservedGeneration = pool.Generation
	r.observeResidency(pool, owner)

	if apiequality.Semantic.DeepEqual(before.Status, pool.Status) {
		return nil
	}
	return r.Status().Patch(ctx, pool, client.MergeFrom(before))
}

func (r *ModelPoolReconciler) markDegraded(ctx context.Context, pool *inferencev1alpha1.ModelPool, members map[string]*inferencev1alpha1.InferenceService, missing []string) (ctrl.Result, error) {
	before := pool.DeepCopy()

	memberStatuses := make([]inferencev1alpha1.ModelPoolMemberStatus, 0, len(pool.Spec.Members))
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		ms := inferencev1alpha1.ModelPoolMemberStatus{Name: name}
		if isvc, ok := members[name]; ok {
			ms.Phase = isvc.Status.Phase
		}
		memberStatuses = append(memberStatuses, ms)
	}
	pool.Status.Members = memberStatuses
	pool.Status.Phase = inferencev1alpha1.ModelPoolPhaseDegraded
	pool.Status.ObservedGeneration = pool.Generation

	sort.Strings(missing)
	apimeta.SetStatusCondition(&pool.Status.Conditions, metav1.Condition{
		Type:               inferencev1alpha1.ConditionModelPoolMembersValid,
		Status:             metav1.ConditionFalse,
		Reason:             "MissingMembers",
		Message:            fmt.Sprintf("Member InferenceServices not found: %v", missing),
		ObservedGeneration: pool.Generation,
	})

	if apiequality.Semantic.DeepEqual(before.Status, pool.Status) {
		return ctrl.Result{RequeueAfter: modelPoolSwapRequeue}, nil
	}
	if err := r.Status().Patch(ctx, pool, client.MergeFrom(before)); err != nil {
		if apierrors.IsConflict(err) {
			//nolint:staticcheck // SA1019: keep the rate-limited retry on a write conflict; RequeueAfter would swap backoff for a fixed delay.
			return ctrl.Result{Requeue: true}, nil
		}
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: modelPoolSwapRequeue}, nil
}

func (r *ModelPoolReconciler) observeResidency(pool *inferencev1alpha1.ModelPool, owner string) {
	for _, m := range pool.Spec.Members {
		name := m.InferenceServiceRef.Name
		val := 0.0
		if name == owner && pool.Status.Phase == inferencev1alpha1.ModelPoolPhaseReady {
			val = 1.0
		}
		llmkubemetrics.ModelPoolResident.WithLabelValues(pool.Namespace, pool.Name, name).Set(val)
	}
}

func (r *ModelPoolReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&inferencev1alpha1.ModelPool{}).
		Watches(
			&inferencev1alpha1.InferenceService{},
			handler.EnqueueRequestsFromMapFunc(r.findModelPoolsForInferenceService),
		).
		Named("modelpool").
		Complete(r)
}

// findModelPoolsForInferenceService enqueues every ModelPool in the changed
// InferenceService's namespace that lists it as a member. Pools do not own
// their members (members are independent, user-managed InferenceServices), so a
// mapfunc watch replaces owner-reference propagation.
func (r *ModelPoolReconciler) findModelPoolsForInferenceService(ctx context.Context, obj client.Object) []reconcile.Request {
	isvc, ok := obj.(*inferencev1alpha1.InferenceService)
	if !ok {
		return nil
	}
	pools := &inferencev1alpha1.ModelPoolList{}
	if err := r.List(ctx, pools, client.InNamespace(isvc.Namespace)); err != nil {
		return nil
	}
	var requests []reconcile.Request
	for i := range pools.Items {
		for _, m := range pools.Items[i].Spec.Members {
			if m.InferenceServiceRef.Name == isvc.Name {
				requests = append(requests, reconcile.Request{
					NamespacedName: types.NamespacedName{
						Name:      pools.Items[i].Name,
						Namespace: pools.Items[i].Namespace,
					},
				})
				break
			}
		}
	}
	return requests
}

// replicasOf returns the member's desired replica count, treating an unset
// spec.replicas as 1 (the InferenceService default).
func replicasOf(isvc *inferencev1alpha1.InferenceService) int32 {
	if isvc.Spec.Replicas == nil {
		return 1
	}
	return *isvc.Spec.Replicas
}

// memberReady reports whether a member InferenceService is serving.
func memberReady(isvc *inferencev1alpha1.InferenceService) bool {
	return isvc != nil && isvc.Status.Phase == PhaseReady
}

// memberSuspended reports whether a member is parked by spec.suspend. The
// InferenceService controller keeps a suspended member's workload at zero
// replicas whatever the pool writes to spec.replicas, so a suspended member can
// never become resident. Selecting one as the slot owner wedges the pool in
// Swapping: the incumbent is already drained, the target never reports Ready,
// and every request against the pool burns its full swapBudget.
func memberSuspended(isvc *inferencev1alpha1.InferenceService) bool {
	return isvc != nil && isvc.Spec.Suspend
}
