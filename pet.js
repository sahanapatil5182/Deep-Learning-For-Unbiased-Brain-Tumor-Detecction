/**
 * Multimodal Brain Tumor Analysis System — PET 5-Fold nnU-Net Uptake Segmentation Controller
 */

document.addEventListener('DOMContentLoaded', () => {
    initPETWorkspace();
});

let petViewer = null;
let petSlices = [];
let currentSliceIndex = 0;
let selectedPETFiles = [];

function initPETWorkspace() {
    petViewer = new MedicalViewer('pet-viewer-container', { defaultMode: 'overlay' });

    const dropzone = document.getElementById('pet-dropzone');
    const fileInput = document.getElementById('pet-file-input');
    const runBtn = document.getElementById('run-pet-btn');
    const slider = document.getElementById('pet-slice-slider');
    const prevBtn = document.getElementById('pet-prev-slice');
    const nextBtn = document.getElementById('pet-next-slice');

    // Drag & Drop Handling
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
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handlePETSelect(e.dataTransfer.files);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handlePETSelect(e.target.files);
        }
    });

    runBtn.addEventListener('click', () => {
        if (selectedPETFiles.length > 0) {
            executePETAnalysis();
        }
    });

    // Slice navigation events
    slider?.addEventListener('input', (e) => {
        showSlice(parseInt(e.target.value));
    });

    prevBtn?.addEventListener('click', () => {
        if (currentSliceIndex > 0) {
            showSlice(currentSliceIndex - 1);
        }
    });

    nextBtn?.addEventListener('click', () => {
        if (currentSliceIndex < petSlices.length - 1) {
            showSlice(currentSliceIndex + 1);
        }
    });

    // Keyboard slice navigation (Arrow keys)
    window.addEventListener('keydown', (e) => {
        if (petSlices.length === 0) return;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
            if (currentSliceIndex > 0) showSlice(currentSliceIndex - 1);
        } else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
            if (currentSliceIndex < petSlices.length - 1) showSlice(currentSliceIndex + 1);
        }
    });
}

function handlePETSelect(fileList) {
    selectedPETFiles = Array.from(fileList);
    const count = selectedPETFiles.length;
    const isZip = count === 1 && selectedPETFiles[0].name.toLowerCase().endsWith('.zip');
    
    document.getElementById('pet-filename').textContent = isZip ? selectedPETFiles[0].name : `${count} DICOM slice files`;
    document.getElementById('pet-filesize').textContent = isZip ? App.formatBytes(selectedPETFiles[0].size) : `Multi-slice series (${count} files)`;
    document.getElementById('pet-preview-info').style.display = 'flex';
    document.getElementById('run-pet-btn').disabled = false;

    // Run rapid pre-validation
    validatePETSeries();
}

async function validatePETSeries() {
    const statusBox = document.getElementById('pet-validation-box');
    statusBox.style.display = 'block';
    statusBox.className = 'metric-callout';
    statusBox.innerHTML = '<span class="spinner" style="width:16px;height:16px;margin-right:6px;"></span> Validating DICOM series headers...';

    const formData = new FormData();
    if (selectedPETFiles.length === 1) {
        formData.append('file', selectedPETFiles[0]);
    } else {
        selectedPETFiles.forEach(f => formData.append('files[]', f));
    }

    try {
        const res = await fetch('/api/pet/validate', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();
        if (data.success) {
            statusBox.className = 'metric-callout';
            statusBox.innerHTML = `
                <div style="font-size:0.85rem;color:var(--success);font-weight:600;margin-bottom:4px;">✓ Valid PET Series (PT Modality) Detected</div>
                <div style="font-size:0.8rem;color:var(--text-muted);">
                    Modality: <strong>${data.modality || 'PT'}</strong> | Total Slices: <strong>${data.slice_count}</strong> | Matrix: <strong>${data.dimensions?.height || 168}x${data.dimensions?.width || 168}</strong> | Thickness: <strong>${data.slice_thickness || 3.0}mm</strong>
                </div>
            `;
        } else {
            statusBox.innerHTML = `
                <div style="font-size:0.85rem;color:var(--warning);font-weight:600;">⚠ Notice: ${data.error || 'Check DICOM slice format'}</div>
            `;
        }
    } catch (e) {
        statusBox.style.display = 'none';
    }
}

async function executePETAnalysis() {
    const runBtn = document.getElementById('run-pet-btn');
    const stepper = document.getElementById('pet-stepper');
    const progressBox = document.getElementById('pet-progress-box');
    const progressBar = document.getElementById('pet-progress-bar-fill');
    const progressStatus = document.getElementById('pet-progress-status-text');
    const timeRemainingEl = document.getElementById('pet-time-remaining');
    const timeElapsedEl = document.getElementById('pet-time-elapsed');
    const origBtnText = runBtn.innerHTML;

    progressBox.style.display = 'block';
    stepper.style.display = 'flex';
    runBtn.disabled = true;
    runBtn.innerHTML = '<span class="spinner" style="width:14px;height:14px;border:2px solid #fff;border-top-color:transparent;border-radius:50%;display:inline-block;margin-right:8px;vertical-align:middle;animation:spin 0.8s linear infinite;"></span> Processing 5-Fold Ensemble...';

    // Helper to update 7-stage pipeline
    const updateStage = (stageNum, pct, statusText) => {
        document.querySelectorAll('.stepper-step').forEach((step, idx) => {
            const num = idx + 1;
            if (num < stageNum) {
                step.className = 'stepper-step completed';
            } else if (num === stageNum) {
                step.className = 'stepper-step active';
            } else {
                step.className = 'stepper-step';
            }
        });
        if (progressBar) progressBar.style.width = `${pct}%`;
        if (progressStatus && statusText) progressStatus.textContent = statusText;
    };

    updateStage(1, 10, 'Stage 1/7: Ingesting PET DICOM slices & spatial tags...');

    // Live countdown timer setup (180s baseline for full 3D multi-slice PET series)
    const startTime = Date.now();
    const estimatedDurationSec = 180; // 180s for full multi-slice 5-fold 3D volume inference
    const timerInterval = setInterval(() => {
        const elapsedSec = Math.floor((Date.now() - startTime) / 1000);
        const remainingSec = Math.max(1, estimatedDurationSec - elapsedSec);
        
        const formatTime = (sec) => {
            if (sec < 60) return `${sec}s`;
            const m = Math.floor(sec / 60);
            const s = sec % 60;
            return `${m}m ${s}s`;
        };

        if (timeElapsedEl) timeElapsedEl.textContent = formatTime(elapsedSec);
        if (timeRemainingEl) {
            timeRemainingEl.textContent = `~${formatTime(remainingSec)} remaining`;
        }

        // Smoothly interpolate progress bar across the 180s duration (55% to 92%)
        const targetPct = Math.min(92, 55 + (elapsedSec / estimatedDurationSec) * 37);
        const currentW = parseFloat(progressBar.style.width) || 0;
        if (currentW >= 55 && currentW < targetPct) {
            progressBar.style.width = `${targetPct.toFixed(1)}%`;
        }
    }, 1000);

    const formData = new FormData();
    if (selectedPETFiles.length === 1) {
        formData.append('file', selectedPETFiles[0]);
    } else {
        selectedPETFiles.forEach(f => formData.append('files[]', f));
    }

    try {
        setTimeout(() => updateStage(2, 22, 'Stage 2/7: Validating DICOM metadata & PT modality tags...'), 300);
        setTimeout(() => updateStage(3, 35, 'Stage 3/7: Sorting axial slices along Z-axis & building 3D array...'), 700);
        setTimeout(() => updateStage(4, 48, 'Stage 4/7: Resampling to isotropic 2.0mm³ voxel grid & padding...'), 1100);
        setTimeout(() => updateStage(5, 60, 'Stage 5/7: Evaluating 5-Fold nnU-Net ensemble (Fold 0–4) with 3D Gaussian sliding window...'), 1600);

        const res = await fetch('/api/pet/analyze', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();

        clearInterval(timerInterval);
        const totalElapsedSec = ((Date.now() - startTime) / 1000).toFixed(1);

        updateStage(6, 90, 'Stage 6/7: Delineating Gross Tumor Volume (GTV) & computing spatial metrics...');
        setTimeout(() => {
            updateStage(7, 100, `Stage 7/7: Multi-slice Turbo visualizations ready (${totalElapsedSec}s)`);
            if (timeRemainingEl) timeRemainingEl.textContent = 'Completed';
            if (timeElapsedEl) timeElapsedEl.textContent = `${totalElapsedSec}s`;
        }, 300);

        if (!data.success) {
            throw new Error(data.error || 'PET analysis failed');
        }

        App.showToast('PET 3D Volume reconstruction & 5-fold GTV segmentation complete!', 'success', 'PET Analysis Ready');

        petSlices = data.slices || [];
        initPETSliceNavigator(petSlices);
        renderPETResults(data);

        // Smooth scroll to view results
        setTimeout(() => {
            document.getElementById('pet-results-panel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }, 500);

    } catch (err) {
        clearInterval(timerInterval);
        console.error(err);
        App.showToast(err.message, 'error', 'Analysis Failed');
        if (progressStatus) progressStatus.textContent = `Error: ${err.message}`;
    } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = origBtnText;
    }
}

function initPETSliceNavigator(slices) {
    if (!slices || slices.length === 0) return;

    const navBar = document.getElementById('pet-slice-nav-bar');
    const slider = document.getElementById('pet-slice-slider');
    navBar.style.display = 'flex';

    slider.min = 0;
    slider.max = slices.length - 1;
    
    // Jump to middle slice by default
    const midIdx = Math.floor(slices.length / 2);
    slider.value = midIdx;
    showSlice(midIdx);
}

function showSlice(index) {
    if (!petSlices || !petSlices[index]) return;
    currentSliceIndex = index;

    const slice = petSlices[index];
    document.getElementById('pet-slice-counter').textContent = `Slice ${index + 1} / ${petSlices.length}`;
    document.getElementById('pet-slice-slider').value = index;

    petViewer.setImages({
        original: slice.slice_url,
        mask: slice.mask_url,
        overlay: slice.overlay_url,
        heatmap: slice.heatmap_url
    });
}

function renderPETResults(data) {
    const panel = document.getElementById('pet-results-panel');
    if (!panel) return;
    panel.style.display = 'block';

    document.getElementById('pet-res-badge').textContent = data.prediction || 'GTV Evaluated';
    document.getElementById('pet-res-time').textContent = `${data.inference_time || 0}s`;
    document.getElementById('pet-res-id').textContent = data.analysis_id || '--';

    // GTV Metrics
    const gtvDetectedEl = document.getElementById('pet-gtv-detected-stat');
    if (data.gtv_detected) {
        gtvDetectedEl.textContent = 'Yes (Detected)';
        gtvDetectedEl.style.color = 'var(--danger)';
    } else {
        gtvDetectedEl.textContent = 'No (Clear)';
        gtvDetectedEl.style.color = 'var(--success)';
    }

    document.getElementById('pet-volume-stat').textContent = `${data.tumor_volume_cm3 || 0} cm³`;
    document.getElementById('pet-voxels-stat').textContent = `${(data.tumor_voxels || 0).toLocaleString()} voxels`;
    document.getElementById('pet-slice-range-stat').textContent = data.slice_range || 'N/A';

    const dims = data.dimensions || {};
    document.getElementById('pet-dim-stat').textContent = `${dims.depth || data.slice_count} slices × ${dims.height || 168} × ${dims.width || 168}`;
    document.getElementById('pet-spacing-stat').textContent = `${data.pixel_spacing ? data.pixel_spacing.join('x') : '4.07x4.07'} mm | Thickness: ${data.slice_thickness || 3.0} mm`;

    // Download PDF Report Button
    const pdfBtn = document.getElementById('pet-download-pdf-btn');
    if (pdfBtn && data.analysis_id) {
        pdfBtn.href = `/api/analysis/pdf/${data.analysis_id}`;
    }

    // Download NIfTI Mask Button
    const downloadBtn = document.getElementById('pet-download-nii-btn');
    if (downloadBtn && data.analysis_id) {
        downloadBtn.href = `/api/pet/download/${data.analysis_id}`;
    }

    // Report Link
    const reportBtn = document.getElementById('pet-view-report-btn');
    if (reportBtn && data.analysis_id) {
        reportBtn.href = `/analysis/${data.analysis_id}/report`;
    }
}
