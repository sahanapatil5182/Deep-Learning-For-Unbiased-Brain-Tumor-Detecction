/**
 * Multimodal Brain Tumor Analysis System — Dashboard View Controller
 */

document.addEventListener('DOMContentLoaded', () => {
    loadDashboardStats();
    loadHardwareDetails();
    loadModelStatuses();
});

async function loadDashboardStats() {
    try {
        const res = await fetch('/api/analysis/stats');
        const data = await res.json();
        if (data.success) {
            document.getElementById('stat-total-count').textContent = data.total_analyses || 0;
            document.getElementById('stat-mri-count').textContent = data.mri_analyses || 0;
            document.getElementById('stat-ct-count').textContent = data.ct_analyses || 0;
            document.getElementById('stat-pet-count').textContent = data.pet_analyses || 0;

            renderRecentAnalyses(data.recent_analyses || []);
        }
    } catch (e) {
        console.error('Failed to load dashboard stats:', e);
    }
}

async function loadHardwareDetails() {
    try {
        const res = await fetch('/api/system/status');
        const data = await res.json();
        if (data.success) {
            const cpuElem = document.getElementById('cpu-usage-val');
            const ramElem = document.getElementById('ram-usage-val');
            const devElem = document.getElementById('system-device-val');
            
            if (cpuElem) cpuElem.textContent = `${data.cpu_usage_pct}%`;
            if (ramElem) ramElem.textContent = `${data.ram_used_gb} / ${data.ram_total_gb} GB (${data.ram_usage_pct}%)`;
            if (devElem) devElem.textContent = `${data.device} (${data.device_name || 'Standard Host'})`;
        }
    } catch (e) {
        console.error('Failed to load hardware status:', e);
    }
}

async function loadModelStatuses() {
    try {
        const res = await fetch('/api/models/status');
        const data = await res.json();
        if (data.success) {
            const models = data.models;
            updateModelBadge('mri-model-status', models.MRI.status, models.MRI.is_loaded);
            updateModelBadge('ct-model-status', models.CT.status, models.CT.is_loaded);
            updateModelBadge('pet-model-status', models.PET.status, models.PET.is_loaded);
        }
    } catch (e) {
        console.error('Failed to load model status:', e);
    }
}

function updateModelBadge(elementId, statusText, isPositive) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.textContent = statusText;
    if (isPositive) {
        el.className = 'badge badge-success';
    } else {
        el.className = 'badge badge-neutral';
    }
}

function renderRecentAnalyses(analyses) {
    const tbody = document.getElementById('recent-analyses-tbody');
    if (!tbody) return;

    if (!analyses || analyses.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="6" style="text-align:center;padding:2.5rem;color:var(--text-subtle);">
                    No analyses recorded yet. Start a new MRI, CT, or PET analysis above.
                </td>
            </tr>
        `;
        return;
    }

    tbody.innerHTML = analyses.map(a => {
        let badgeClass = 'badge-mri';
        if (a.modality === 'CT') badgeClass = 'badge-ct';
        if (a.modality === 'PET') badgeClass = 'badge-pet';

        const isTumor = a.prediction.toLowerCase().includes('tumor');
        const predBadge = isTumor ? 'badge-danger' : 'badge-success';

        return `
            <tr>
                <td><strong class="mono" style="font-size:0.85rem;color:var(--primary);">${a.analysis_id}</strong></td>
                <td><span class="badge ${badgeClass}">${a.modality}</span></td>
                <td><span class="badge ${predBadge}">${a.prediction}</span></td>
                <td><span class="mono">${a.inference_time}s</span></td>
                <td style="color:var(--text-subtle);font-size:0.82rem;">${a.created_at || 'Just now'}</td>
                <td>
                    <a href="/analysis/${a.analysis_id}/report" class="btn btn-secondary btn-sm">View Report</a>
                </td>
            </tr>
        `;
    }).join('');
}
