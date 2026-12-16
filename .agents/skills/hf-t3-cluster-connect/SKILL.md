---
name: hf-t3-cluster-connect
description: Set up or troubleshoot a personal Hugging Face Science cluster environment in T3 Code Desktop over SSH through Okta sft. Use for login-node access, provider PATH issues, stale localhost links, or optional Tailscale HTTPS access to the user's Mac.
---

# Connect T3 Desktop to the Hugging Face cluster

Each person uses their own cluster account, checkout and provider sign-in. T3 Desktop on the Mac connects to a login node over SSH through Okta’s `sft` client. Tailscale HTTPS is a separate route to the Mac’s T3 server from another personal device.

Start on the machine that runs Desktop. If already on the cluster, skip the SSH commands and check the login shell and project directly. For a walkthrough, explain the steps without connecting. For a connection request, use only the assigned host. Leave sign-ins and pairing links in the user's own UI. Keep credentials, full server lists and configuration dumps out of chat.

## Check the Mac and SSH alias

Identify the user's assigned SSH alias, expected login node, cluster username and provider command (for example `codex` or `claude`). Use the existing configuration or ask for missing details. The alias and the hostname returned by the node can differ.

1. Check the Mac is on the team's Tailscale network with `tailscale status --peers=false`. Check `command -v sft`. If either is missing, follow the team's enrollment instructions.
2. Set `node` to the assigned login node. Filter the list with `sft list-servers | grep -F -- "$node"` and check for the exact node. If authentication has expired, have the user complete `sft login`. If the node is absent, confirm the assignment before continuing.
3. Run the [SSH check](scripts/check-ssh.sh) from the skill directory. Set `alias_name` to the SSH alias. The first command inspects OpenSSH's effective configuration without opening a session.

```sh
sh scripts/check-ssh.sh "$alias_name"
```

The check looks for `sft proxycommand` in `ssh -G`. If it is missing, inspect `sft ssh-config` and the matching host entries. Preserve existing settings. Only merge the generated block into `~/.ssh/config` when the user requests configuration changes. Recheck the alias. See [Okta SSH setup](https://help.okta.com/asa/en-us/content/topics/adv_server_access/docs/setup/ssh.htm).

## Verify the remote account and provider

For the first connection, run the following command in an interactive Mac terminal. Verify any new host key through the team's trusted channel. Stop if the node, account or home directory is unexpected.

```sh
ssh "$alias_name" 'hostname && whoami && printf "%s\n" "$HOME"'
```

Set `node` and `account` to the independently expected values and `provider` to the CLI name. The remote check tests unattended SSH, verifies identity and runs `command -v` in the non-interactive login shell that T3 uses.

```sh
sh scripts/check-ssh.sh --remote "$alias_name" "$node" "$account" "$provider"
```

If interactive SSH works but batch mode fails, renew the `sft` session and check the SSH user and host key. Keep host verification enabled.

For a missing provider, compare these two commands **on the cluster**. Set `provider` in that shell first.

```sh
command -v "$provider"
sh -lc 'command -v "$1"' check-provider "$provider"
```

If only the first command succeeds, add the executable's directory to the remote login shell's `PATH`. A common location is `$HOME/.local/bin`. If both fail, check whether the approved CLI is installed on the cluster. Sign in there with the user's own provider account.

## Connect in T3 Desktop

Reuse an existing SSH environment for this alias. Otherwise open **Settings → Environments → Add environment → SSH**, enter the alias and use the user's remote username if prompted. Name it **Cluster**. Desktop installs or reuses the remote runtime under `~/.t3/runtime` and manages port forwarding. Save the SSH alias as the connection target. The forwarded localhost port can change.

Open the user's checkout in **Cluster**. Check the execution environment in the T3 project terminal.

```sh
hostname
whoami
git rev-parse --show-toplevel
```

Compare all three with the intended node, account and checkout. If the terminal shows the Mac, switch environments and repeat. Have the user confirm the selected provider responds in the remote project. Report SSH, project location and provider readiness separately. A CLI path alone cannot confirm sign-in. Leave compute jobs to the cluster scheduler.

If a linked environment says **unreachable** while Desktop works, check for a stale localhost port. Agent-to-agent links are optional and have their own connection state. See [T3 remote access](https://t3.codes/docs/remote-access).

## Optional access from another personal device

Only set this up when the user wants to reach the Mac from another device. Both devices need access to the same tailnet, a private Tailscale network. Check MagicDNS, HTTPS certificates and access to the Mac on TCP 443.

1. Select the **local Mac** in Desktop. Open **Settings → Sharing & access → Tailscale HTTPS**.
2. Check `tailscale serve status` on the Mac. Look for a tailnet-only HTTPS route to the local T3 server. Use the displayed port. Keep the route private.
3. Have the user open a one-time pairing link directly on their own device. Keep the Mac awake and T3 running.
4. Verify the selected environment on the second device. Pairing reaches the Mac. If Cluster is unavailable there, use the SSH environment in Desktop. Check the terminal identity again before remote work.

See [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve) for private HTTPS routing.
