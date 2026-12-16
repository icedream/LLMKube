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

// A declared lora block is published as written, so the one thing worth
// flagging is a selection the engine cannot resolve: a token that is neither a
// declared tag nor the all/none words.
func TestLoraSelectionOutsideTags(t *testing.T) {
	tags := []string{"pi", "p3", "cyber"}
	cases := []struct {
		name    string
		lora    *inferencev1alpha1.RouterBackendModelInfoLora
		want    string
		outside bool
	}{
		{
			name: "singles and pairs",
			lora: &inferencev1alpha1.RouterBackendModelInfoLora{
				Tags:     tags,
				Variants: []string{"none", "pi", "cyber", "pi,cyber", "all"},
				Default:  "pi,p3",
			},
		},
		{
			name: "unknown tag in a pair",
			lora: &inferencev1alpha1.RouterBackendModelInfoLora{
				Tags:     tags,
				Variants: []string{"pi", "pi,qwen"},
			},
			want:    "pi,qwen",
			outside: true,
		},
		{
			name: "unknown default",
			lora: &inferencev1alpha1.RouterBackendModelInfoLora{
				Tags:    tags,
				Default: "cyber,abl",
			},
			want:    "cyber,abl",
			outside: true,
		},
		{
			name: "empty token",
			lora: &inferencev1alpha1.RouterBackendModelInfoLora{
				Tags:     tags,
				Variants: []string{"pi,,cyber"},
			},
			want:    "pi,,cyber",
			outside: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, outside := loraSelectionOutsideTags(tc.lora)
			if outside != tc.outside || got != tc.want {
				t.Errorf("loraSelectionOutsideTags = (%q, %v), want (%q, %v)", got, outside, tc.want, tc.outside)
			}
		})
	}
}
