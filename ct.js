/**
 * Multimodal Brain Tumor Analysis System — CT Classification Workspace Controller
 */

document.addEventListener('DOMContentLoaded', () => {
    initCTWorkspace();
});

let selectedCTFile = null;

function initCTWorkspace() {
    const dropzone = document.getElementById('ct-dropzone');
    const fileInput = document.getElementById('ct-file-input');
    const runBtn = document.getElementById('run-ct-btn');

    // Drag & Drop
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleCTSelect(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            handleCTSelect(e.target.files[0]);
        }
    });

    runBtn.addEventListener('click', () => {
        if (selectedCTFile) {
            executeCTAnalysis();
        }
    });
}

function handleCTSelect(file) {
    selectedCTFile = file;
    document.getElementById('ct-filename').textContent = file.name;
    document.getElementById('ct-filesize').textContent = App.formatBytes(file.size);
    document.getElementById('ct-preview-info').style.display = 'flex';
    document.getElementById('run-ct-btn').disabled = false;

    const isDicom = file.name.toLowerCase().endsWith('.dcm') || file.name.toLowerCase().endsWith('.dicom');
    
    if (!isDicom) {
        const reader = new FileReader();
        reader.onload = (e) => {
            document.getElementById('ct-preview-img').src = e.target.result;
            document.getElementById('ct-preview-img').style.display = 'block';
            document.getElementById('ct-dcm-placeholder').style.display = 'none';
        };
        reader.readAsDataURL(file);
    } else {
        document.getElementById('ct-preview-img').style.display = 'none';
        document.getElementById('ct-dcm-placeholder').style.display = 'flex';
        document.getElementById('ct-dcm-filename').textContent = file.name;
    }
}

async function executeCTAnalysis() {
    const runBtn = document.getElementById('run-ct-btn');
    const progressContainer = document.getElementById('ct-progress-container');
    const progressFill = document.getElementById('ct-progress-fill');
    const statusText = document.getElementById('ct-status-text');

    runBtn.disabled = true;
    progressContainer.style.display = 'block';
    progressFill.style.width = '35%';
    statusText.textContent = 'Running EfficientNet-B0 classification...';

    const formData = new FormData();
    formData.append('image', selectedCTFile);

    try {
        progressFill.style.width = '70%';
        const res = await fetch('/api/ct/analyze', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();
        progressFill.style.width = '100%';

        if (!data.success) {
            throw new Error(data.error || 'CT classification failed');
        }

        statusText.textContent = 'Classification complete!';
        App.showToast('CT Brain Tumor Classification completed!', 'success', 'Classification Ready');

        if (data.preview_url) {
            document.getElementById('ct-preview-img').src = data.preview_url;
            document.getElementById('ct-preview-img').style.display = 'block';
            document.getElementById('ct-dcm-placeholder').style.display = 'none';
        }

        renderCTResults(data);

    } catch (err) {
        console.error(err);
        statusText.textContent = 'Error during CT analysis.';
        App.showToast(err.message, 'error', 'Analysis Failed');
    } finally {
        runBtn.disabled = false;
        setTimeout(() => {
            progressContainer.style.display = 'none';
        }, 1500);
    }
}

function renderCTResults(data) {
    const panel = document.getElementById('ct-results-panel');
    if (!panel) return;
    panel.style.display = 'block';

    const isTumor = data.prediction === 'Tumor';
    const badge = document.getElementById('ct-res-badge');
    badge.className = `badge ${isTumor ? 'badge-danger' : 'badge-success'}`;
    badge.textContent = data.prediction;

    const confPct = Math.round(data.confidence * 1000) / 10;
    document.getElementById('ct-res-confidence').textContent = `${confPct}%`;
    document.getElementById('ct-res-time').textContent = `${data.inference_time}s`;
    document.getElementById('ct-res-id').textContent = data.analysis_id;

    // Probabilities
    const probs = data.probabilities || { Healthy: 0, Tumor: 0 };
    const pHealthy = Math.round(probs.Healthy * 1000) / 10;
    const pTumor = Math.round(probs.Tumor * 1000) / 10;

    document.getElementById('ct-prob-healthy-txt').textContent = `${pHealthy}%`;
    document.getElementById('ct-prob-tumor-txt').textContent = `${pTumor}%`;

    document.getElementById('ct-prob-healthy-bar').style.width = `${pHealthy}%`;
    document.getElementById('ct-prob-tumor-bar').style.width = `${pTumor}%`;

    // Report & PDF Links
    const pdfBtn = document.getElementById('ct-download-pdf-btn');
    if (pdfBtn) {
        pdfBtn.href = `/api/analysis/pdf/${data.analysis_id}`;
        pdfBtn.style.display = 'inline-flex';
    }

    const reportBtn = document.getElementById('ct-view-report-btn');
    if (reportBtn) {
        reportBtn.href = `/analysis/${data.analysis_id}/report`;
        reportBtn.style.display = 'inline-flex';
    }
}
