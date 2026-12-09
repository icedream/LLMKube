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
	"encoding/json"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestEmbeddingDimensionsRequest(t *testing.T) {
	cases := []struct {
		name string
		body string
		want int
	}{
		{"absent", `{"input":"x","model":"m"}`, 0},
		{"valid", `{"input":"x","dimensions":512}`, 512},
		{"zero", `{"input":"x","dimensions":0}`, 0},
		{"negative", `{"input":"x","dimensions":-4}`, 0},
		{"fractional", `{"input":"x","dimensions":512.5}`, 0},
		{"string", `{"input":"x","dimensions":"512"}`, 0},
		{"null", `{"input":"x","dimensions":null}`, 0},
		{"not json", `input=x`, 0},
		{"array input", `{"input":["a","b"],"dimensions":256}`, 256},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := embeddingDimensionsRequest([]byte(tc.body)); got != tc.want {
				t.Fatalf("embeddingDimensionsRequest(%s) = %d, want %d", tc.body, got, tc.want)
			}
		})
	}
}

// embeddingResponse builds the payload llama.cpp returns for a batch of n
// vectors of the given width, with the fields a client also needs.
func embeddingResponse(n, width int) string {
	vectors := make([][]float64, n)
	for i := range vectors {
		vectors[i] = make([]float64, width)
		for j := range vectors[i] {
			vectors[i][j] = float64((i+1)*(j+1)) / float64(width)
		}
	}
	payload := map[string]any{
		"model":  "embed-phantomglass",
		"object": "list",
		"usage":  map[string]int{"prompt_tokens": 9, "total_tokens": 9},
		"data":   []map[string]any{},
	}
	data := payload["data"].([]map[string]any)
	for i, vec := range vectors {
		data = append(data, map[string]any{"object": "embedding", "index": i, "embedding": vec})
	}
	payload["data"] = data
	encoded, err := json.Marshal(payload)
	if err != nil {
		panic(err)
	}
	return string(encoded)
}

func newEmbeddingResponse(body string) *http.Response {
	header := http.Header{}
	header.Set("Content-Type", "application/json")
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     header,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func decodeVectors(t *testing.T, body string) (map[string]json.RawMessage, [][]float64) {
	t.Helper()
	var top map[string]json.RawMessage
	if err := json.Unmarshal([]byte(body), &top); err != nil {
		t.Fatalf("unmarshal top level: %v", err)
	}
	var data []struct {
		Index     int       `json:"index"`
		Embedding []float64 `json:"embedding"`
	}
	if err := json.Unmarshal(top["data"], &data); err != nil {
		t.Fatalf("unmarshal data: %v", err)
	}
	vectors := make([][]float64, len(data))
	for i, item := range data {
		if item.Index != i {
			t.Fatalf("data[%d].index = %d, want %d", i, item.Index, i)
		}
		vectors[i] = item.Embedding
	}
	return top, vectors
}

func TestTruncateEmbeddingResponse(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)

	t.Run("truncates and renormalises", func(t *testing.T) {
		resp := newEmbeddingResponse(embeddingResponse(3, 2560))
		rec := httptest.NewRecorder()

		if done := truncateEmbeddingResponse(rec, resp, 1024, "embed", logger); done {
			t.Fatal("truncateEmbeddingResponse answered the client, want the response passed on")
		}
		body := mustRead(t, resp)
		if resp.ContentLength != int64(len(body)) {
			t.Fatalf("Content-Length = %d, body has %d bytes", resp.ContentLength, len(body))
		}
		top, vectors := decodeVectors(t, body)
		if len(vectors) != 3 {
			t.Fatalf("got %d vectors, want 3", len(vectors))
		}
		for i, vec := range vectors {
			if len(vec) != 1024 {
				t.Fatalf("vector %d has %d dimensions, want 1024", i, len(vec))
			}
			var sum float64
			for _, v := range vec {
				sum += v * v
			}
			if got := math.Sqrt(sum); math.Abs(got-1) > 1e-9 {
				t.Fatalf("vector %d has norm %v, want 1", i, got)
			}
		}
		if got := string(top["usage"]); !strings.Contains(got, "prompt_tokens") {
			t.Fatalf("usage was not preserved: %s", got)
		}
		if got := string(top["model"]); got != `"embed-phantomglass"` {
			t.Fatalf("model = %s, want embed-phantomglass", got)
		}
	})

	t.Run("native width passes through untouched", func(t *testing.T) {
		body := embeddingResponse(2, 1024)
		resp := newEmbeddingResponse(body)
		t.Cleanup(func() { _ = resp.Body.Close() })
		rec := httptest.NewRecorder()

		if done := truncateEmbeddingResponse(rec, resp, 1024, "embed", logger); done {
			t.Fatal("truncateEmbeddingResponse answered the client")
		}
		if got := mustRead(t, resp); got != body {
			t.Fatalf("body changed for a native-width request:\n%s", got)
		}
	})

	t.Run("over-large request is a 400", func(t *testing.T) {
		resp := newEmbeddingResponse(embeddingResponse(1, 1024))
		t.Cleanup(func() { _ = resp.Body.Close() })
		rec := httptest.NewRecorder()

		if done := truncateEmbeddingResponse(rec, resp, 2048, "embed", logger); !done {
			t.Fatal("truncateEmbeddingResponse passed an impossible width through")
		}
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", rec.Code)
		}
		if !strings.Contains(rec.Body.String(), "2048") || !strings.Contains(rec.Body.String(), "1024") {
			t.Fatalf("error does not name both widths: %s", rec.Body.String())
		}
	})

	t.Run("no dimensions leaves the body alone", func(t *testing.T) {
		body := embeddingResponse(1, 2560)
		resp := newEmbeddingResponse(body)
		t.Cleanup(func() { _ = resp.Body.Close() })
		if done := truncateEmbeddingResponse(httptest.NewRecorder(), resp, 0, "embed", logger); done {
			t.Fatal("answered the client for a request without dimensions")
		}
		if got := mustRead(t, resp); got != body {
			t.Fatalf("body changed: %s", got)
		}
	})

	t.Run("non-json body passes through", func(t *testing.T) {
		body := "<html>not json</html>"
		resp := newEmbeddingResponse(body)
		t.Cleanup(func() { _ = resp.Body.Close() })
		if done := truncateEmbeddingResponse(httptest.NewRecorder(), resp, 512, "embed", logger); done {
			t.Fatal("answered the client for a non-JSON body")
		}
		if got := mustRead(t, resp); got != body {
			t.Fatalf("body = %q, want it untouched", got)
		}
	})

	t.Run("string embeddings pass through", func(t *testing.T) {
		body := `{"data":[{"embedding":"AAAAAAAAAAA=","index":0}],"model":"m"}`
		resp := newEmbeddingResponse(body)
		t.Cleanup(func() { _ = resp.Body.Close() })
		if done := truncateEmbeddingResponse(httptest.NewRecorder(), resp, 8, "embed", logger); done {
			t.Fatal("answered the client for a base64 body")
		}
		if got := mustRead(t, resp); got != body {
			t.Fatalf("body = %q, want it untouched", got)
		}
	})

	t.Run("sse passes through", func(t *testing.T) {
		body := embeddingResponse(1, 2560)
		resp := newEmbeddingResponse(body)
		resp.Header.Set("Content-Type", "text/event-stream")
		if done := truncateEmbeddingResponse(httptest.NewRecorder(), resp, 512, "embed", logger); done {
			t.Fatal("answered the client for an SSE response")
		}
	})

	t.Run("upstream error passes through", func(t *testing.T) {
		resp := newEmbeddingResponse(embeddingResponse(1, 2560))
		resp.StatusCode = http.StatusInternalServerError
		if done := truncateEmbeddingResponse(httptest.NewRecorder(), resp, 512, "embed", logger); done {
			t.Fatal("answered the client for an upstream error")
		}
	})
}

func mustRead(t *testing.T, resp *http.Response) string {
	t.Helper()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return string(body)
}
