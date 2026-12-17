export default function (pi) {
    const schema = JSON.parse(process.env.ATLAS_TOOL);
    pi.registerTool({
        name: "atlas_project",
        label: "Project",
        description: schema.description,
        parameters: schema.inputSchema,
        executionMode: "sequential",
        async execute(_id, args, signal) {
            const result = await fetch(process.env.ATLAS_URL, {
                method: "POST",
                headers: {
                    "Authorization": "Bearer " + process.env.ATLAS_CAPABILITY,
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ jsonrpc: "2.0", id: _id, method: "tools/call",
                    params: { name: "project", arguments: args } }),
                signal,
                redirect: "error",
            });
            if (!result.ok) throw new Error("Project endpoint unavailable");
            const response = await result.json();
            if (response.error) throw new Error("Invalid project action");
            return { content: response.result.content, details: {} };
        },
    });
}
