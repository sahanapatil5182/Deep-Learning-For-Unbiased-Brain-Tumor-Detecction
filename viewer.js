/**
 * Multimodal Brain Tumor Analysis System — Medical Image Viewer
 * Features: Zoom, Pan, Reset, Brightness, Contrast, Layer Opacity, Fullscreen
 */

class MedicalViewer {
    constructor(containerId, options = {}) {
        this.container = document.getElementById(containerId);
        if (!this.container) return;

        this.options = Object.assign({
            showBrightnessContrast: true,
            showOpacitySlider: true,
            defaultMode: 'overlay' // 'original', 'mask', 'overlay'
        }, options);

        this.scale = 1.0;
        this.panX = 0;
        this.panY = 0;
        this.isDragging = false;
        this.startX = 0;
        this.startY = 0;
        
        this.brightness = 100;
        this.contrast = 100;
        this.opacity = 100;

        this.layers = {
            original: null,
            mask: null,
            overlay: null,
            heatmap: null
        };
        this.activeMode = this.options.defaultMode;

        this.initDOM();
        this.bindEvents();
    }

    initDOM() {
        this.container.classList.add('viewer-container');
        this.container.innerHTML = `
            <div class="viewer-toolbar">
                <div class="viewer-controls layer-buttons">
                    <button type="button" class="viewer-btn ${this.activeMode === 'original' ? 'active' : ''}" data-mode="original">Original</button>
                    <button type="button" class="viewer-btn ${this.activeMode === 'mask' ? 'active' : ''}" data-mode="mask">Mask</button>
                    <button type="button" class="viewer-btn ${this.activeMode === 'overlay' ? 'active' : ''}" data-mode="overlay">Overlay</button>
                </div>
                <div class="viewer-controls tool-buttons">
                    <div class="slider-group" title="Overlay Opacity">
                        <span>Opacity:</span>
                        <input type="range" class="viewer-opacity-slider" min="0" max="100" value="100" style="width:70px;">
                    </div>
                    <div class="slider-group" title="Brightness">
                        <span>Bright:</span>
                        <input type="range" class="viewer-bright-slider" min="50" max="200" value="100" style="width:65px;">
                    </div>
                    <div class="slider-group" title="Contrast">
                        <span>Contrast:</span>
                        <input type="range" class="viewer-contrast-slider" min="50" max="200" value="100" style="width:65px;">
                    </div>
                    <button type="button" class="viewer-btn btn-zoom-in" title="Zoom In">+</button>
                    <button type="button" class="viewer-btn btn-zoom-out" title="Zoom Out">-</button>
                    <button type="button" class="viewer-btn btn-reset" title="Reset View">Reset</button>
                    <button type="button" class="viewer-btn btn-fullscreen" title="Fullscreen">⛶</button>
                </div>
            </div>
            <div class="viewer-canvas-area">
                <div class="viewer-image-wrapper">
                    <img class="viewer-img-base" src="" alt="Medical Scan" draggable="false" style="display:none;">
                    <img class="viewer-img-overlay" src="" alt="Segmentation Layer" draggable="false" style="display:none; position:absolute; top:0; left:0; width:100%; height:100%; pointer-events:none;">
                </div>
            </div>
        `;

        this.wrapper = this.container.querySelector('.viewer-image-wrapper');
        this.canvasArea = this.container.querySelector('.viewer-canvas-area');
        this.baseImg = this.container.querySelector('.viewer-img-base');
        this.overlayImg = this.container.querySelector('.viewer-img-overlay');
    }

    setImages({ original, mask, overlay, heatmap }) {
        this.layers.original = original;
        this.layers.mask = mask;
        this.layers.overlay = overlay;
        this.layers.heatmap = heatmap;
        this.updateView();
    }

    setMode(mode) {
        this.activeMode = mode;
        const btns = this.container.querySelectorAll('.layer-buttons .viewer-btn');
        btns.forEach(b => {
            if (b.dataset.mode === mode) b.classList.add('active');
            else b.classList.remove('active');
        });
        this.updateView();
    }

    updateView() {
        if (!this.baseImg) return;

        let src = '';
        if (this.activeMode === 'original') {
            src = this.layers.original;
            this.overlayImg.style.display = 'none';
        } else if (this.activeMode === 'mask') {
            src = this.layers.mask || this.layers.original;
            this.overlayImg.style.display = 'none';
        } else if (this.activeMode === 'overlay') {
            src = this.layers.overlay || this.layers.original;
            this.overlayImg.style.display = 'none';
        } else if (this.activeMode === 'heatmap') {
            src = this.layers.heatmap || this.layers.original;
            this.overlayImg.style.display = 'none';
        }

        if (src) {
            this.baseImg.src = src;
            this.baseImg.style.display = 'block';
        }
        this.applyTransform();
    }

    applyTransform() {
        if (!this.wrapper) return;
        this.wrapper.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.scale})`;
        this.wrapper.style.filter = `brightness(${this.brightness}%) contrast(${this.contrast}%)`;
        this.wrapper.style.opacity = `${this.opacity / 100}`;
    }

    reset() {
        this.scale = 1.0;
        this.panX = 0;
        this.panY = 0;
        this.brightness = 100;
        this.contrast = 100;
        this.opacity = 100;

        const bSlider = this.container.querySelector('.viewer-bright-slider');
        const cSlider = this.container.querySelector('.viewer-contrast-slider');
        const oSlider = this.container.querySelector('.viewer-opacity-slider');
        if (bSlider) bSlider.value = 100;
        if (cSlider) cSlider.value = 100;
        if (oSlider) oSlider.value = 100;

        this.applyTransform();
    }

    bindEvents() {
        // Mode Buttons
        this.container.querySelectorAll('.layer-buttons .viewer-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                this.setMode(btn.dataset.mode);
            });
        });

        // Zoom In / Out
        this.container.querySelector('.btn-zoom-in')?.addEventListener('click', () => {
            this.scale = Math.min(this.scale + 0.25, 4.0);
            this.applyTransform();
        });
        this.container.querySelector('.btn-zoom-out')?.addEventListener('click', () => {
            this.scale = Math.max(this.scale - 0.25, 0.5);
            this.applyTransform();
        });

        // Reset
        this.container.querySelector('.btn-reset')?.addEventListener('click', () => this.reset());

        // Fullscreen
        this.container.querySelector('.btn-fullscreen')?.addEventListener('click', () => {
            if (!document.fullscreenElement) {
                this.container.requestFullscreen?.().catch(e => console.error(e));
            } else {
                document.exitFullscreen?.();
            }
        });

        // Sliders
        this.container.querySelector('.viewer-bright-slider')?.addEventListener('input', (e) => {
            this.brightness = e.target.value;
            this.applyTransform();
        });
        this.container.querySelector('.viewer-contrast-slider')?.addEventListener('input', (e) => {
            this.contrast = e.target.value;
            this.applyTransform();
        });
        this.container.querySelector('.viewer-opacity-slider')?.addEventListener('input', (e) => {
            this.opacity = e.target.value;
            this.applyTransform();
        });

        // Mouse Pan
        this.canvasArea.addEventListener('mousedown', (e) => {
            if (e.button !== 0) return; // Left click only
            this.isDragging = true;
            this.startX = e.clientX - this.panX;
            this.startY = e.clientY - this.panY;
            this.canvasArea.style.cursor = 'grabbing';
        });

        window.addEventListener('mousemove', (e) => {
            if (!this.isDragging) return;
            this.panX = e.clientX - this.startX;
            this.panY = e.clientY - this.startY;
            this.applyTransform();
        });

        window.addEventListener('mouseup', () => {
            if (this.isDragging) {
                this.isDragging = false;
                this.canvasArea.style.cursor = 'default';
            }
        });

        // Wheel Zoom
        this.canvasArea.addEventListener('wheel', (e) => {
            e.preventDefault();
            const delta = e.deltaY * -0.0015;
            this.scale = Math.min(Math.max(0.5, this.scale + delta), 4.0);
            this.applyTransform();
        }, { passive: false });
    }
}

window.MedicalViewer = MedicalViewer;
