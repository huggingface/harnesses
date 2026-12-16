# T3 skills

Each directory contains a skill you can use in T3 Code. Install it on the machine where the agent runs. For cluster setup, start in a local T3 thread on your Mac.

| Skill | When to use it |
| --- | --- |
| [`hf-t3-cluster-connect`](hf-t3-cluster-connect/SKILL.md) | Connect T3 Desktop to your cluster account, check SSH and the provider CLI, or troubleshoot a stale environment link. |
| [`share`](share/SKILL.md) | Share a thread using your own configured `t3-share` CLI. Install this skill separately if you need it. It contains no CLI, listener, account or credentials. |

## Use the cluster skill in this checkout

Clone [huggingface/harnesses](https://github.com/huggingface/harnesses) and open it as a local project in T3 Desktop. The repository links the cluster skill into `.agents/skills/` and `.claude/skills/`. In a new Codex thread, try this request.

> Use $hf-t3-cluster-connect to check my Mac's SSH configuration for my assigned cluster alias. Stop before opening a remote session.

If the skill is missing, check the selected environment, the provider’s skill directory and **Settings → Tools** in T3. Start a new session after changing the installation.

## Use a skill across projects

From the repository root on macOS or Linux, link the skill into your provider's user directory. The example uses [Codex](https://developers.openai.com/codex/skills/). For Claude Code, set `dest="$HOME/.claude/skills"` instead. To install the sharing instructions, set `skill=share`. Keep any existing personal skill with the same name.

```sh
skill=hf-t3-cluster-connect
dest="$HOME/.agents/skills"
if [ ! -f "skills/$skill/SKILL.md" ]; then
    echo "Run this from the harnesses repository root."
elif [ -e "$dest/$skill" ] || [ -L "$dest/$skill" ]; then
    echo "Already present at $dest/$skill. Left unchanged."
else
    mkdir -p "$dest" && ln -s "$PWD/skills/$skill" "$dest/$skill"
fi
```

Keep the checkout in place. Run `git pull --ff-only` there to update linked skills. To use a skill in a remote cluster thread, repeat the installation from a checkout on the cluster using your remote home directory. Share the skill directory or repository link. Keep SSH settings, credentials and pairing links private.
