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

package router

import (
	"context"
	"strings"
	"testing"
	"time"
)

// A parked member never becomes resident, so an activation for one would hold
// the caller for the whole swap budget and then fail anyway. The swap fails at
// once, without touching the member.
func TestActivatorRefusesSuspendedTarget(t *testing.T) {
	fake := newFakeMemberController()
	fake.suspended["judge"] = true
	fake.setPhase("coder", modelReadyPhase)
	a := NewActivator(context.Background(), fake, "r", nil)

	start := time.Now()
	release, err := a.Acquire(context.Background(), budgetPool("judge", 30*time.Second))
	if release != nil {
		release()
	}
	if err == nil {
		t.Fatal("Acquire for a suspended member succeeded")
	}
	if !strings.Contains(err.Error(), "suspended") {
		t.Errorf("Acquire err = %v, want it to name the suspension", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Errorf("Acquire took %s; a parked member must fail without waiting for a load", elapsed)
	}
	if got := fake.activateCount("judge"); got != 0 {
		t.Errorf("judge activate count = %d, want 0", got)
	}
}
