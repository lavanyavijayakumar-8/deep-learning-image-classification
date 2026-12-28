document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("imageInput");
    const browseBtn = document.getElementById("browseBtn");
    const changeBtn = document.getElementById("changeBtn");
    const dropPrompt = document.getElementById("dropPrompt");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const fileInfo = document.getElementById("fileInfo");
    const clientError = document.getElementById("clientError");
    const uploadForm = document.getElementById("uploadForm");
    const submitBtn = document.getElementById("submitBtn");
    const btnText = document.getElementById("btnText");
    const btnSpinner = document.getElementById("btnSpinner");

    if (!dropZone || !fileInput) return;

    const MAX_BYTES = 5 * 1024 * 1024;
    const ALLOWED_EXTS = [".jpg", ".jpeg", ".png"];

    function showClientError(msg) {
        clientError.textContent = msg;
        clientError.classList.remove("d-none");
    }

    function clearClientError() {
        clientError.textContent = "";
        clientError.classList.add("d-none");
    }

    function handleFileSelection(file) {
        clearClientError();
        if (!file) return;

        const nameLower = file.name.toLowerCase();
        const hasValidExt = ALLOWED_EXTS.some((ext) => nameLower.endsWith(ext));
        if (!hasValidExt) {
            showClientError("Unsupported file type. Please select a JPG, JPEG, or PNG image.");
            fileInput.value = "";
            return;
        }

        if (file.size > MAX_BYTES) {
            showClientError("File size exceeds 5 MB. Please choose a smaller image.");
            fileInput.value = "";
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            const sizeKB = (file.size / 1024).toFixed(1);
            fileInfo.textContent = `${file.name} (${sizeKB} KB)`;
            dropPrompt.classList.add("d-none");
            previewContainer.classList.remove("d-none");
        };
        reader.readAsDataURL(file);
    }

    browseBtn?.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    changeBtn?.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropZone.addEventListener("click", () => {
        if (previewContainer.classList.contains("d-none")) {
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files[0]) {
            handleFileSelection(fileInput.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("drag-over");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer?.files;
        if (files && files.length > 0) {
            fileInput.files = files;
            handleFileSelection(files[0]);
        }
    });

    uploadForm?.addEventListener("submit", (e) => {
        if (!fileInput.files || fileInput.files.length === 0) {
            e.preventDefault();
            showClientError("Please select an image before submitting.");
            return;
        }
        if (submitBtn && btnText && btnSpinner) {
            submitBtn.disabled = true;
            btnText.classList.add("d-none");
            btnSpinner.classList.remove("d-none");
        }
    });
});
