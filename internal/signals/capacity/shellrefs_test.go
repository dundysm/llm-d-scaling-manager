package capacity

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"

	"github.com/llm-d-incubation/llm-d-scaling-manager/internal/inferenceengine"
)

// A shell is recognised by its shape. Every spelling of `<shell> [options] -c
// script` yields the script's words, and anything that is not one keeps the
// argv as it is.
func TestCollectArgsRecognisesShellInvocations(t *testing.T) {
	const script = "vllm serve m --max-num-batched-tokens 65536"
	split := []string{"vllm", "serve", "m", "--max-num-batched-tokens", "65536"}
	for _, tc := range []struct {
		name    string
		command []string
		args    []string
		want    []string
	}{
		{"sh -c", []string{"/bin/sh", "-c", script}, nil, split},
		{"bash -c, script in args", []string{"/bin/bash", "-c"}, []string{script}, split},
		{"bare bash", []string{"bash", "-c", script}, nil, split},
		{"another path", []string{"/usr/bin/bash", "-c"}, []string{script}, split},
		{"dash", []string{"/bin/dash", "-c", script}, nil, split},
		{"through env", []string{"/usr/bin/env", "bash", "-c", script}, nil, split},
		{"env with an assignment", []string{"env", "FOO=1", "sh", "-c", script}, nil, split},
		{"behind an init", []string{"tini", "--", "/bin/sh", "-c", script}, nil, split},
		{"-ec", []string{"/bin/bash", "-ec"}, []string{script}, split},
		{"-xc", []string{"bash", "-xc", script}, nil, split},
		{"-lc", []string{"sh", "-lc", script}, nil, split},
		{"-euxc", []string{"bash", "-euxc", script}, nil, split},
		{"-ce", []string{"bash", "-ce", script}, nil, split},
		{"option before -c", []string{"bash", "-x", "-c"}, []string{script}, split},
		{"-e -c", []string{"bash", "-e", "-c", script}, nil, split},
		{"-o pipefail before -c", []string{"bash", "-e", "-o", "pipefail", "-c", script}, nil, split},
		{"-euo pipefail -c", []string{"bash", "-euo", "pipefail", "-c", script}, nil, split},
		{"+o before -c", []string{"bash", "+o", "history", "-c", script}, nil, split},
		{"long option before -c", []string{"bash", "--noprofile", "--norc", "-c", script}, nil, split},
		{"--rcfile before -c", []string{"bash", "--rcfile", "/etc/rc", "-c", script}, nil, split},
		{"-- before the script", []string{"sh", "-c", "--", script}, nil, split},
		{"trailing positional args", []string{"sh", "-c", script, "engine"}, nil, split},

		// Not a -c invocation: the argv is returned unchanged.
		{"script file", []string{"bash", "/start.sh"}, []string{"--max-num-batched-tokens", "8192"},
			[]string{"bash", "/start.sh", "--max-num-batched-tokens", "8192"}},
		{"script file after options", []string{"bash", "-x", "/start.sh", "--dtype", "half"}, nil,
			[]string{"bash", "-x", "/start.sh", "--dtype", "half"}},
		{"-c and no script", []string{"/bin/sh", "-c"}, nil, []string{"/bin/sh", "-c"}},
		{"not a shell", []string{"/bin/bashful", "-c", script}, nil, []string{"/bin/bashful", "-c", script}},
		{"exec form", []string{"vllm", "serve", "m"}, []string{"--dtype", "half"},
			[]string{"vllm", "serve", "m", "--dtype", "half"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, collectArgs(tc.command, tc.args))
		})
	}
}

// The parsers read every flag of a script whatever the shell's spelling. Each
// row used to read as a complete configuration of engine defaults (#665).
func TestEngineParsersReadScriptsBehindAnyShellSpelling(t *testing.T) {
	const vllmScript = ". /shared-config/env.sh\n" +
		"vllm serve /models/m \\\n" +
		"--max-num-seqs $MAX_NUM_SEQ \\\n" +
		"--max-num-batched-tokens 65536 \\\n" +
		"--tensor-parallel-size $TP_SIZE \\\n" +
		"--no-enable-prefix-caching"
	const sglangScript = "python3 -m sglang.launch_server --model-path m " +
		"--mem-fraction-static=0.8 --max-running-requests 128"
	env := []corev1.EnvVar{{Name: "MAX_NUM_SEQ", Value: "64"}, {Name: "TP_SIZE", Value: "2"}}

	for _, shell := range [][]string{
		{"/bin/bash", "-c"},
		{"/usr/bin/bash", "-c"},
		{"/usr/bin/env", "bash", "-c"},
		{"/bin/bash", "-ec"},
		{"bash", "-x", "-c"},
		{"sh", "-lc"},
		{"bash", "-euo", "pipefail", "-c"},
	} {
		t.Run(strings.Join(shell, " "), func(t *testing.T) {
			c := vllmContainer(shell, env...)
			c.Args = []string{vllmScript}
			p := ParseEngineArgs(inferenceengine.EngineVLLM, deploymentWithContainers(c))
			require.True(t, p.Complete(), "unresolved: %v", p.Unresolved)
			assert.Equal(t, int64(65536), p.MaxNumBatchedTokens)
			assert.Equal(t, int64(65536), p.EffectiveMaxBatchedTokens)
			assert.Equal(t, int64(64), p.MaxNumSeqs)
			assert.Equal(t, 2, p.TensorParallelSize)
			assert.True(t, p.PrefixCachingDisabled)

			s := ParseEngineArgs(inferenceengine.EngineSGLang, deploymentWithContainers(corev1.Container{
				Name: "sglang", Image: "lmsysorg/sglang:v0.5.0", Command: shell, Args: []string{sglangScript},
			}))
			assert.Equal(t, 0.8, s.GpuMemoryUtilization)
			assert.Equal(t, int64(128), s.MaxNumSeqs)
		})
	}
}
