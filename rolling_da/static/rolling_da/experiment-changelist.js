document.addEventListener("DOMContentLoaded", () => {
    const button = document.querySelector("#copy-experiment-alt-ids");
    if (!button) {
        return;
    }

    button.addEventListener("click", async () => {
        const altIds = button.dataset.experimentAltIds;
        try {
            await navigator.clipboard.writeText(altIds);
        } catch {
            const textArea = document.createElement("textarea");
            textArea.value = altIds;
            document.body.append(textArea);
            textArea.select();
            document.execCommand("copy");
            textArea.remove();
        }
        button.value = "Copied";
    });
});
