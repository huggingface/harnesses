# T3 skills

Each directory contains a skill you can use in T3 Code. Install it on the machine where the agent runs. For cluster setup, start in a local T3 thread on your Mac.

| Skill | When to use it |
| --- | --- |
| [`hf-t3-cluster-connect`](hf-t3-cluster-connect/SKILL.md) | Connect T3 Desktop to your cluster account, check SSH and the provider CLI, or troubleshoot a stale environment link. |
| [`msgboard-share`](msgboard-share/SKILL.md) | Install the bundled `t3-share` CLI and share a T3 thread using your own msgboard guest. |

## Use the skills in this checkout

Clone [huggingface/harnesses](https://github.com/huggingface/harnesses) and open it as a local project in T3 Desktop. The skill files live in `.agents/skills/`. Each relative symlink in `.claude/skills/` points to the corresponding directory in `.agents/skills/`.

| Task | Codex | Claude Code |
| --- | --- | --- |
| Check the cluster setup | `$hf-t3-cluster-connect` | `/hf-t3-cluster-connect` |
| Check this thread’s sharing status | `$msgboard-share status` | `/msgboard-share status` |

Opening the checkout does not start sharing. Invoking `msgboard-share` without arguments requests ongoing sharing for the current thread. Add `stop` to end it. If a skill is missing, check the selected environment and **Settings → Tools** in T3, then start a new session.

## Set up Msgboard Share

On the machine running T3 Desktop, ask Codex for `$msgboard-share install` or Claude Code for `/msgboard-share install`. You can also install it yourself from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
sh .agents/skills/msgboard-share/scripts/install.sh
t3-share --help
```

Installation preserves existing commands and sharing settings. If the shell cannot find the command, add the directory printed by `uv tool dir --bin` to your T3 environment's `PATH`.

For a new setup, use the [guest configuration instructions](msgboard-share/SKILL.md#connect-an-existing-guest) in your own terminal. Run `t3-share channels` and `t3-share check CHANNEL` to verify access without posting. Choose a channel when you first share, for example `$msgboard-share #work`. Everyone in that channel can see the thread title and link.

For automatic replies, keep one `t3-share watch` process running on the T3 host. Ctrl-C stops the listener. Use `$msgboard-share stop` or `/msgboard-share stop` in T3 to end sharing for one thread.

## Use a skill across projects

From the repository root on macOS or Linux, link the skill into your provider's user directory. The example uses [Codex](https://developers.openai.com/codex/skills/). For Claude Code, set `dest="$HOME/.claude/skills"` instead. To link the sharing skill, set `skill=msgboard-share`. Keep any existing personal skill with the same name.

```sh
skill=hf-t3-cluster-connect
dest="$HOME/.agents/skills"
if [ ! -f ".agents/skills/$skill/SKILL.md" ]; then
    echo "Run this from the harnesses repository root."
elif [ -e "$dest/$skill" ] || [ -L "$dest/$skill" ]; then
    echo "Already present at $dest/$skill. Left unchanged."
else
    mkdir -p "$dest" && ln -s "$PWD/.agents/skills/$skill" "$dest/$skill"
fi
```

Keep the checkout in place. Run `git pull --ff-only` there to update linked skills. To use the cluster skill remotely, repeat the installation from a checkout on the cluster using your remote home directory. For Msgboard Share, install the CLI on the machine with the local T3 thread database. Share the whole skill directory or repository link. Keep SSH settings, credentials and pairing links private.
