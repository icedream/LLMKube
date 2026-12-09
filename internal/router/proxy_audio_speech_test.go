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
	"io"
	"net/http"
	"strings"
	"testing"
)

// TTS reaches a local backend through the unnamed-POST fallthrough: its body
// carries "model" where the matcher reads it, and the response is binary.
func TestProxyMountsAudioSpeech(t *testing.T) {
	h := newProxyHarness(t)
	// Not text on purpose: the request is JSON-read, the response must not be.
	body := strings.Repeat("RIFF\x00\x01\x02\x03WAVEfmt ", 5000)
	h.localBack.body.Store(&body)

	resp := h.postPath(t, "/v1/audio/speech", map[string]any{
		"model": "qwen3-coder",
		"voice": "Sam",
		"input": "hello",
	})
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/audio/speech = %d, want 200", resp.StatusCode)
	}
	if got := h.localBack.LastPath(); got != "/v1/audio/speech" {
		t.Errorf("upstream path = %q, want /v1/audio/speech", got)
	}
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	if string(got) != body {
		t.Errorf("body came back as %d bytes, want the %d the backend sent", len(got), len(body))
	}
	if resp.ContentLength >= 0 {
		t.Errorf("Content-Length = %d: the upstream length is dropped with the other hop-by-hop headers", resp.ContentLength)
	}
}

// A backend's own 429 is a busy signal, not a fault: it stays in rotation where
// a 5xx quarantines it.
func TestBusyStatusKeepsBackendHealthy(t *testing.T) {
	h := newProxyHarness(t)

	busy := `{"error":{"message":"in-flight handle cap reached","type":"rate_limit_error","code":"busy"}}`
	h.localBack.body.Store(&busy)
	h.localBack.status.Store(http.StatusTooManyRequests)
	resp := h.postPath(t, "/v1/audio/speech", map[string]any{"model": "qwen3-coder", "input": "hi"})
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("upstream 429 arrived as %d, want it forwarded", resp.StatusCode)
	}
	if !h.proxy.Dispatcher().IsHealthy("local-qwen") {
		t.Fatal("a 429 quarantined the backend; only a 5xx may")
	}
}
