/**
 * Multimodal Brain Tumor Analysis System - MRI Controller
 * Supports dual diagnostic modes:
 * 1. 4-Class Classification & Grad-CAM (EfficientNet-B0)
 * 2. Pixel-Level Boundary Segmentation (BRISC2025 U-Net ResNet-34)
 */

document.addEventListener('DOMContentLoaded', () => {
    initMRIWorkspace();
});

let selectedMRIFile = null;
let currentMode = 'classification'; // 'classification' or 'segmentation'

function initMRIWorkspace() {
    const dropzone = document.getElementById('mri-dropzone');
    const fileInput = document.getElementById('mri-file-input');
    const runBtn = document.getElementById('run-mri-btn');

    // Mode Selector Buttons
    const btnCls = document.getElementById('btn-mode-classification');
    const btnSeg = document.getElementById('btn-mode-segmentation');

    if (btnCls && btnSeg) {
        btnCls.addEventListener('click', () => setMRIMode('classification'));
        btnSeg.addEventListener('click', () => setMRIMode('segmentation'));
    }

    // Drag & Drop
    if (dropzone) {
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
                handleMRISelect(e.dataTransfer.files[0]);
            }
        });
    }

    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleMRISelect(e.target.files[0]);
            }
        });
    }

    if (runBtn) {
        runBtn.addEventListener('click', () => {
            if (selectedMRIFile) {
                executeMRIAnalysis();
            }
        });
    }
}

function setMRIMode(mode) {
    currentMode = mode;
    const typeInput = document.getElementById('mri-analysis-type');
    if (typeInput) typeInput.value = mode;

    const btnCls = document.getElementById('btn-mode-classification');
    const btnSeg = document.getElementById('btn-mode-segmentation');
    const titleEl = document.getElementById('mri-mode-title');
    const descEl = document.getElementById('mri-mode-desc');
    const badgeEl = document.getElementById('mri-mode-badge');
    const btnText = document.getElementById('run-mri-btn-text');

    // Benchmark tables
    const clsTable = document.getElementById('mri-cls-benchmark-table');
    const segTable = document.getElementById('mri-seg-benchmark-table');
    const benchTitle = document.getElementById('mri-benchmark-title');
    const benchSub = document.getElementById('mri-benchmark-subtitle');
    const disclaimer = document.getElementById('mri-seg-evaluation-disclaimer');

    if (mode === 'segmentation') {
        if (btnSeg) btnSeg.classList.add('active');
        if (btnCls) btnCls.classList.remove('active');

        if (titleEl) {
            titleEl.textContent = 'Tumor Segmentation:';
            titleEl.style.color = '#10b981';
        }
        if (descEl) descEl.textContent = '4-Class pixel boundary localization, multi-class mask & tumor area (ResNet34 U-Net)';
        if (badgeEl) {
            badgeEl.textContent = '4-Class U-Net';
            badgeEl.className = 'badge badge-success';
        }
        if (btnText) btnText.textContent = 'Run Segmentation';

        if (clsTable) clsTable.style.display = 'none';
        if (segTable) segTable.style.display = 'table';
        if (disclaimer) disclaimer.style.display = 'block';
        if (benchTitle) benchTitle.textContent = 'Segmentation Benchmark';
        if (benchSub) benchSub.textContent = 'Test performance against synthetic/pseudo segmentation masks';

    } else {
        if (btnCls) btnCls.classList.add('active');
        if (btnSeg) btnSeg.classList.remove('active');

        if (titleEl) {
            titleEl.textContent = 'Tumor Classification:';
            titleEl.style.color = 'var(--accent-primary)';
        }
        if (descEl) descEl.textContent = '4-Class staging & Grad-CAM visual explainability heatmap';
        if (badgeEl) {
            badgeEl.textContent = 'EfficientNet-B0';
            badgeEl.className = 'badge badge-primary';
        }
        if (btnText) btnText.textContent = 'Run Analysis';

        if (clsTable) clsTable.style.display = 'table';
        if (segTable) segTable.style.display = 'none';
        if (disclaimer) disclaimer.style.display = 'none';
        if (benchTitle) benchTitle.textContent = 'Classification Benchmark';
        if (benchSub) benchSub.textContent = 'Evaluation on independent Brain Tumor MRI Test Dataset';
    }

    // Reset previous results panel if switching modes
    const clsPanel = document.getElementById('mri-classification-panel');
    const segPanel = document.getElementById('mri-segmentation-panel');
    const singleView = document.getElementById('mri-single-view');
    const dualView = document.getElementById('mri-dual-view');
    const triView = document.getElementById('mri-tri-view');

    if (clsPanel) clsPanel.style.display = 'none';
    if (segPanel) segPanel.style.display = 'none';

    // If an image is already selected, show its single preview
    if (selectedMRIFile) {
        if (singleView) singleView.style.display = 'block';
        if (dualView) dualView.style.display = 'none';
        if (triView) triView.style.display = 'none';
    }
}

function handleMRISelect(file) {
    selectedMRIFile = file;
    const filenameEl = document.getElementById('mri-filename');
    const filesizeEl = document.getElementById('mri-filesize');
    const previewInfo = document.getElementById('mri-preview-info');
    const runBtn = document.getElementById('run-mri-btn');

    if (filenameEl) filenameEl.textContent = file.name;
    if (filesizeEl) filesizeEl.textContent = (window.App && App.formatBytes) ? App.formatBytes(file.size) : (file.size / 1024).toFixed(1) + ' KB';
    if (previewInfo) previewInfo.style.display = 'flex';
    if (runBtn) runBtn.disabled = false;

    // Reset views
    const singleView = document.getElementById('mri-single-view');
    const dualView = document.getElementById('mri-dual-view');
    const triView = document.getElementById('mri-tri-view');
    const clsPanel = document.getElementById('mri-classification-panel');
    const segPanel = document.getElementById('mri-segmentation-panel');

    if (singleView) singleView.style.display = 'block';
    if (dualView) dualView.style.display = 'none';
    if (triView) triView.style.display = 'none';
    if (clsPanel) clsPanel.style.display = 'none';
    if (segPanel) segPanel.style.display = 'none';

    // Load preview
    const reader = new FileReader();
    reader.onload = (e) => {
        const previewImg = document.getElementById('mri-preview-img');
        const emptyPlaceholder = document.getElementById('mri-empty-placeholder');
        if (previewImg) {
            previewImg.src = e.target.result;
            previewImg.style.display = 'block';
        }
        if (emptyPlaceholder) emptyPlaceholder.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

async function executeMRIAnalysis() {
    const runBtn = document.getElementById('run-mri-btn');
    const progressContainer = document.getElementById('mri-progress-container');
    const progressFill = document.getElementById('mri-progress-fill');
    const statusText = document.getElementById('mri-status-text');

    if (runBtn) runBtn.disabled = true;
    if (progressContainer) progressContainer.style.display = 'block';
    if (progressFill) progressFill.style.width = '25%';

    if (currentMode === 'segmentation') {
        if (statusText) statusText.textContent = 'Preprocessing & executing BRISC2025 U-Net segmentation...';
    } else {
        if (statusText) statusText.textContent = 'Preprocessing & executing EfficientNet-B0 classification...';
    }

    const formData = new FormData();
    formData.append('image', selectedMRIFile);
    formData.append('task_type', currentMode);

    try {
        if (progressFill) progressFill.style.width = '65%';
        const res = await fetch('/api/mri/analyze', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();
        if (progressFill) progressFill.style.width = '100%';

        if (!data.success) {
            throw new Error(data.error || 'MRI analysis failed');
        }

        if (statusText) statusText.textContent = 'Analysis complete!';
        
        if (data.task_type === 'segmentation') {
            if (window.App && App.showToast) {
                App.showToast('MRI Tumor Boundary Segmentation completed successfully!', 'success', 'Segmentation Ready');
            }
            renderMRISegmentationResults(data);
        } else {
            if (window.App && App.showToast) {
                App.showToast('MRI Brain Tumor Classification completed successfully!', 'success', 'Classification Ready');
            }
            renderMRIClassificationResults(data);
        }

    } catch (err) {
        console.error(err);
        if (statusText) statusText.textContent = 'Error during analysis.';
        if (window.App && App.showToast) {
            App.showToast(err.message, 'error', 'Analysis Failed');
        } else {
            alert(err.message);
        }
    } finally {
        if (runBtn) runBtn.disabled = false;
        setTimeout(() => {
            if (progressContainer) progressContainer.style.display = 'none';
        }, 1500);
    }
}

function renderMRIClassificationResults(data) {
    const panel = document.getElementById('mri-classification-panel');
    const segPanel = document.getElementById('mri-segmentation-panel');
    if (segPanel) segPanel.style.display = 'none';
    if (panel) panel.style.display = 'block';

    const pred = data.prediction;
    const badge = document.getElementById('mri-res-badge');
    if (badge) {
        badge.textContent = pred;
        if (pred === 'No Tumor') {
            badge.className = 'badge badge-success';
        } else {
            badge.className = 'badge badge-danger';
        }
    }

    const confVal = data.confidence > 1 ? data.confidence : (data.confidence * 100);
    const timeEl = document.getElementById('mri-res-time');
    const confEl = document.getElementById('mri-res-confidence');
    const idEl = document.getElementById('mri-res-id');

    if (timeEl) timeEl.textContent = data.inference_time + 's';
    if (confEl) confEl.textContent = confVal.toFixed(2) + '%';
    if (idEl) idEl.textContent = data.analysis_id;

    // Probabilities
    const probs = data.probabilities || {};
    const getProbPct = (val) => {
        if (typeof val !== 'number') return 0;
        return val > 1 ? val : (val * 100);
    };

    const gliomaConf = getProbPct(probs['Glioma']);
    const meningiomaConf = getProbPct(probs['Meningioma']);
    const noTumorConf = getProbPct(probs['No Tumor']);
    const pituitaryConf = getProbPct(probs['Pituitary Tumor']);

    const setProb = (txtId, barId, val) => {
        const txt = document.getElementById(txtId);
        const bar = document.getElementById(barId);
        if (txt) txt.textContent = val.toFixed(2) + '%';
        if (bar) bar.style.width = Math.min(val, 100) + '%';
    };

    setProb('mri-prob-glioma-txt', 'mri-prob-glioma-bar', gliomaConf);
    setProb('mri-prob-meningioma-txt', 'mri-prob-meningioma-bar', meningiomaConf);
    setProb('mri-prob-notumor-txt', 'mri-prob-notumor-bar', noTumorConf);
    setProb('mri-prob-pituitary-txt', 'mri-prob-pituitary-bar', pituitaryConf);

    // Visual Views: Dual View
    const singleView = document.getElementById('mri-single-view');
    const dualView = document.getElementById('mri-dual-view');
    const triView = document.getElementById('mri-tri-view');

    if (singleView) singleView.style.display = 'none';
    if (triView) triView.style.display = 'none';
    if (dualView) dualView.style.display = 'block';

    if (data.original_url) {
        const origImg = document.getElementById('mri-res-original-img');
        if (origImg) origImg.src = data.original_url;
    }
    if (data.overlay_url) {
        const gradcamImg = document.getElementById('mri-res-gradcam-img');
        if (gradcamImg) gradcamImg.src = data.overlay_url;
    }

    // PDF & Report links
    const pdfBtn = document.getElementById('mri-download-pdf-btn');
    if (pdfBtn) {
        pdfBtn.href = '/api/analysis/pdf/' + data.analysis_id;
        pdfBtn.style.display = 'inline-flex';
    }

    const reportBtn = document.getElementById('mri-view-report-btn');
    if (reportBtn) {
        reportBtn.href = '/analysis/' + data.analysis_id + '/report';
        reportBtn.style.display = 'inline-flex';
    }
}

function renderMRISegmentationResults(data) {
    const clsPanel = document.getElementById('mri-classification-panel');
    const panel = document.getElementById('mri-segmentation-panel');
    if (clsPanel) clsPanel.style.display = 'none';
    if (panel) panel.style.display = 'block';

    const sm = data.spatial_metrics || {};
    const badge = document.getElementById('mri-seg-badge');
    if (badge) {
        if (sm.tumor_detected) {
            badge.textContent = data.prediction || 'Tumor Detected';
            badge.className = 'badge badge-danger';
        } else {
            badge.textContent = 'No Tumor Detected';
            badge.className = 'badge badge-success';
        }
    }

    const confVal = data.confidence > 1 ? data.confidence : (data.confidence * 100);
    const timeEl = document.getElementById('mri-seg-time');
    const confEl = document.getElementById('mri-seg-confidence');
    const idEl = document.getElementById('mri-seg-id');

    if (timeEl) timeEl.textContent = data.inference_time + 's';
    if (confEl) confEl.textContent = confVal.toFixed(2) + '%';
    if (idEl) idEl.textContent = data.analysis_id;

    // Spatial Metric Values (Pixel count and percentage - no mm² without spatial metadata)
    const pixelsEl = document.getElementById('mri-seg-pixels-val');
    const pctEl = document.getElementById('mri-seg-pct-val');

    if (pixelsEl) pixelsEl.textContent = (sm.tumor_pixels || 0).toLocaleString() + ' px';
    if (pctEl) pctEl.textContent = (sm.tumor_area_percentage || 0) + '%';

    // Per-Class Pixel Distribution
    const dist = sm.class_distribution || {};
    const gEl = document.getElementById('mri-seg-dist-glioma');
    const mEl = document.getElementById('mri-seg-dist-meningioma');
    const pEl = document.getElementById('mri-seg-dist-pituitary');

    if (gEl && dist.glioma) {
        gEl.textContent = `${(dist.glioma.pixel_count || 0).toLocaleString()} px (${dist.glioma.percentage || 0}%)`;
    }
    if (mEl && dist.meningioma) {
        mEl.textContent = `${(dist.meningioma.pixel_count || 0).toLocaleString()} px (${dist.meningioma.percentage || 0}%)`;
    }
    if (pEl && dist.pituitary) {
        pEl.textContent = `${(dist.pituitary.pixel_count || 0).toLocaleString()} px (${dist.pituitary.percentage || 0}%)`;
    }

    // Visual Views: Tri-Panel View
    const singleView = document.getElementById('mri-single-view');
    const dualView = document.getElementById('mri-dual-view');
    const triView = document.getElementById('mri-tri-view');

    if (singleView) singleView.style.display = 'none';
    if (dualView) dualView.style.display = 'none';
    if (triView) triView.style.display = 'block';

    if (data.original_url) {
        const origImg = document.getElementById('mri-seg-original-img');
        if (origImg) origImg.src = data.original_url;
    }
    if (data.mask_url) {
        const maskImg = document.getElementById('mri-seg-mask-img');
        if (maskImg) maskImg.src = data.mask_url;
    }
    if (data.overlay_url) {
        const overlayImg = document.getElementById('mri-seg-overlay-img');
        if (overlayImg) overlayImg.src = data.overlay_url;
    }

    // PDF & Report links
    const pdfBtn = document.getElementById('mri-seg-download-pdf-btn');
    if (pdfBtn) {
        pdfBtn.href = '/api/analysis/pdf/' + data.analysis_id;
        pdfBtn.style.display = 'inline-flex';
    }

    const reportBtn = document.getElementById('mri-seg-view-report-btn');
    if (reportBtn) {
        reportBtn.href = '/analysis/' + data.analysis_id + '/report';
        reportBtn.style.display = 'inline-flex';
    }
}
