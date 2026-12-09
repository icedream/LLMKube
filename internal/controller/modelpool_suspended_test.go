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
	"testing"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// A suspended member never reports Ready, so choosing one as the owner leaves
// the swap unfinished and drains the incumbent for a member that cannot load.
func TestResolveSlotOwnerSuspended(t *testing.T) {
	suspended := func(scaled map[string]int32, names ...string) map[string]*inferencev1alpha1.InferenceService {
		members := membersMap(scaled)
		for _, n := range names {
			members[n].Spec.Suspend = true
		}
		return members
	}
	tests := []struct {
		name    string
		pool    *inferencev1alpha1.ModelPool
		members map[string]*inferencev1alpha1.InferenceService
		want    string
	}{
		{
			name:    "warm pool, suspended activation does not displace resident",
			pool:    mpoolFor("coder", "", "", "coder", "judge"),
			members: suspended(map[string]int32{"coder": 1, "judge": 1}, "judge"),
			want:    "coder",
		},
		{
			name:    "warm pool, suspended pending swap is ignored",
			pool:    mpoolFor("coder", "judge", "", "coder", "judge"),
			members: suspended(map[string]int32{"coder": 1, "judge": 0}, "judge"),
			want:    "coder",
		},
		{
			name:    "warm pool, suspended resident falls back to default",
			pool:    mpoolFor("coder", "", "judge", "coder", "judge"),
			members: suspended(map[string]int32{"coder": 1, "judge": 0}, "coder"),
			want:    "judge",
		},
		{
			name:    "cold pool, suspended default stays cold",
			pool:    mpoolFor("", "", "coder", "coder", "judge"),
			members: suspended(map[string]int32{"coder": 0, "judge": 0}, "coder"),
			want:    "",
		},
		{
			name:    "cold pool, suspended pending does not block a fresh activation",
			pool:    mpoolFor("", "coder", "", "coder", "judge"),
			members: suspended(map[string]int32{"coder": 0, "judge": 1}, "coder"),
			want:    "judge",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := resolveSlotOwner(tc.pool, tc.members); got != tc.want {
				t.Errorf("resolveSlotOwner = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMemberSuspended(t *testing.T) {
	if memberSuspended(nil) {
		t.Error("memberSuspended(nil) = true, want false")
	}
	on := isvcReplicas(1)
	on.Spec.Suspend = true
	if !memberSuspended(on) {
		t.Error("memberSuspended(suspend=true) = false, want true")
	}
	if memberSuspended(isvcReplicas(1)) {
		t.Error("memberSuspended(suspend unset) = true, want false")
	}
}
