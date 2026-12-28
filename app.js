/**
 * Multimodal Brain Tumor Analysis System — Global Application Controller
 */

const App = {
    init() {
        this.initToastContainer();
        this.highlightActiveNav();
        this.fetchSystemStatus();
    },

    // Toast Notification Engine
    initToastContainer() {
        if (!document.getElementById('toast-container')) {
            const container = document.createElement('div');
            container.id = 'toast-container';
            container.className = 'toast-container';
            document.body.appendChild(container);
        }
    },

    showToast(message, type = 'info', title = '') {
        const container = document.getElementById('toast-container');
        if (!container) return;

        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;

        let iconSvg = `
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
        `;
        if (type === 'success') {
            iconSvg = `
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
                    <polyline points="22 4 12 14.01 9 11.01"></polyline>
                </svg>
            `;
        } else if (type === 'error') {
            iconSvg = `
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="15" y1="9" x2="9" y2="15"></line>
                    <line x1="9" y1="9" x2="15" y2="15"></line>
                </svg>
            `;
        }

        toast.innerHTML = `
            <div style="flex-shrink:0;">${iconSvg}</div>
            <div style="flex:1;">
                ${title ? `<div style="font-weight:700;font-size:0.88rem;color:var(--text-main);margin-bottom:2px;">${title}</div>` : ''}
                <div style="font-size:0.82rem;color:var(--text-muted);">${message}</div>
            </div>
            <button onclick="this.parentElement.remove()" style="background:none;border:none;color:var(--text-light);cursor:pointer;padding:4px;">✕</button>
        `;

        container.appendChild(toast);

        setTimeout(() => {
            if (toast.parentElement) {
                toast.style.opacity = '0';
                toast.style.transform = 'translateY(10px)';
                toast.style.transition = 'all 0.3s ease';
                setTimeout(() => toast.remove(), 300);
            }
        }, 5000);
    },

    // Sidebar navigation active state
    highlightActiveNav() {
        const currentPath = window.location.pathname;
        const navLinks = document.querySelectorAll('.nav-item');
        navLinks.forEach(link => {
            const href = link.getAttribute('href');
            if (href === currentPath || (currentPath !== '/' && href !== '/' && currentPath.startsWith(href))) {
                link.classList.add('active');
            } else {
                link.classList.remove('active');
            }
        });
    },

    // Fetch hardware & model status for top bar
    async fetchSystemStatus() {
        try {
            const res = await fetch('/api/system/status');
            const data = await res.json();
            if (data.success) {
                const devicePill = document.getElementById('device-pill');
                if (devicePill) {
                    devicePill.textContent = data.device;
                    if (data.device === 'CUDA') {
                        devicePill.style.background = '#dcfce7';
                        devicePill.style.color = '#15803d';
                    }
                }
            }
        } catch (e) {
            console.warn('System status fetch failed:', e);
        }
    },

    // Helper: format bytes
    formatBytes(bytes, decimals = 2) {
        if (!+bytes) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
    }
};

document.addEventListener('DOMContentLoaded', () => App.init());
