/**
 * Base Calibration Class
 * ======================
 * 
 * Shared functionality for all calibration types (intrinsic, eye-in-hand, etc.)
 * Provides common methods for image handling, UI management, and API interactions.
 */

class BaseCalibration {
    constructor(calibrationType) {
        this.calibrationType = calibrationType;
        this.sessionId = this.generateSessionId();
        this.uploadedImages = [];
        this.calibrationResults = null;
        this.currentView = 'images';
        
        this.inputVersion = 0;
        this.initializeModal();
        this.initializeChessboard();
        // After upload handlers copy the files into FormData, allow reselecting the same files.
        document.addEventListener('change', event => {
            if (event.target.matches('#image-files, #paired-files, #pose-files')) event.target.value = '';
        });
        document.querySelector('.btn-apply-config')?.addEventListener('click', () => this.invalidateResults());
        document.getElementById('image-comparison-table')?.addEventListener('change', () => this.invalidateResults());
    }
    
    // ========================================
    // Session and ID Management
    // ========================================
    
    generateSessionId() {
        return `${this.calibrationType}_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    }
    
    // ========================================
    // Chessboard Configuration Integration
    // ========================================
    
    initializeChessboard() {
        console.log('Initializing chessboard using shared ChessboardConfig module...');
        
        // Create instance of shared ChessboardConfig
        this.chessboardConfig = new ChessboardConfig({
            statusCallback: (message, type) => this.showStatus(message, type)
        });
        
        // Initialize the chessboard config
        this.chessboardConfig.initialize();
        
        // Set up global access for template onclick handlers
        window.chessboardConfig = this.chessboardConfig;
        
        // Set up integration with chessboard configuration
        if (this.chessboardConfig.applyConfiguration) {
            // Store reference to original method
            this.chessboardConfig._originalApplyConfiguration = this.chessboardConfig.applyConfiguration.bind(this.chessboardConfig);
        }
        
        // Initial display update
        this.updateChessboardDisplay();
    }

    updateChessboardDisplay() {
        // Update the chessboard display using the shared module
        if (this.chessboardConfig && this.chessboardConfig.updateChessboardDisplay) {
            this.chessboardConfig.updateChessboardDisplay();
        }
    }
    
    // ========================================
    // Image Upload Handling
    // ========================================
    
    async handleImageUpload(files) {
        console.log('🚀 handleImageUpload called with files:', files);
        console.log('📊 Number of files:', files.length);
        
        const formData = new FormData();
        formData.append('session_id', this.sessionId);
        formData.append('calibration_type', this.calibrationType);
        
        console.log('🆔 Session ID:', this.sessionId);
        console.log('📝 Calibration type:', this.calibrationType);
        
        let validFiles = 0;
        for (let file of files) {
            if (file.type.startsWith('image/')) {
                formData.append('files', file);
                validFiles++;
                console.log('✅ Added file:', file.name, 'type:', file.type);
            } else {
                console.log('❌ Skipped non-image file:', file.name, 'type:', file.type);
            }
        }
        
        if (validFiles === 0) {
            console.error('❌ No valid image files found!');
            this.showStatus('No valid image files selected', 'error');
            return;
        }
        
        console.log('📤 Uploading', validFiles, 'files...');

        try {
            this.showStatus(`Uploading ${this.getImageUploadMessage()}...`, 'info');
            
            console.log('🌐 Sending request to /api/upload_images');
            const response = await fetch('/api/upload_images', {
                method: 'POST',
                body: formData
            });
            
            console.log('📥 Response received:', response.status, response.statusText);
            const result = await response.json();
            console.log('📄 Response data:', result);
            
            if (result.error) {
                console.error('❌ Server error:', result.error);
                this.showStatus(`Error: ${result.error}`, 'error');
                return;
            }
            
            // Backend returns all images (existing + new), so just replace the array
            const allImages = result.files || [];
            this.uploadedImages = allImages;
            this.invalidateResults();
            
            console.log('✅ Upload successful, total images:', allImages.length);
            this.showStatus(result.message, 'success');
            this.updateUI();
            this.displayUploadedImages();
            this.onImagesUploaded(); // Hook for subclasses
            
        } catch (error) {
            console.error('💥 Upload failed with error:', error);
            this.showStatus(`Upload failed: ${error.message}`, 'error');
        }
    }
    
    // Hook methods for subclasses to override
    getImageUploadMessage() {
        return 'images';
    }
    
    onImagesUploaded() {
        // Override in subclasses if needed
    }
    
    // ========================================
    // Image Management
    // ========================================
    
    invalidateResults() {
        this.calibrationResults = null;
        this.inputVersion++;
        for (const id of ['calibration-metrics', 'progress-info', 'download-btn']) {
            const element = document.getElementById(id);
            if (element) element.style.display = 'none';
        }
        const link = document.getElementById('report-link');
        if (link) {
            link.hidden = true;
            link.removeAttribute('href');
        }
        for (const cell of document.querySelectorAll('#image-comparison-body td[id]')) {
            cell.replaceChildren();
        }
    }

    async removeImage(index) {
        const image = this.uploadedImages[index];
        if (!image) return;
        try {
            const response = await fetch('/api/remove_image', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({session_id: this.sessionId, name: image.name})
            });
            const result = await response.json();
            if (!response.ok) throw Error(result.error || 'Image removal failed');
            this.uploadedImages = result.images;
            if (this.uploadedPoses) this.uploadedPoses = result.poses;
            this.invalidateResults();
            this.updateUI();
            this.displayUploadedImages();
            this.onImagesChanged();
        } catch (error) {
            this.showStatus(error.message, 'error');
        }
    }

    async clearAllImages() {
        if (this.uploadedImages.length === 0) return;
        
        if (!confirm(`Are you sure you want to remove all ${this.uploadedImages.length} images?`)) {
            return;
        }
        
        try {
            // Clear from backend session
            const response = await fetch(`/api/clear_session/${this.sessionId}`, { method: 'POST' });
            if (!response.ok) throw Error((await response.json()).error);
            this.invalidateResults();
            
            // Reset local data
            this.uploadedImages = [];
            this.calibrationResults = null;
            this.sessionId = this.generateSessionId();
            
            // Reset UI
            this.resetUIAfterClear();
            
            this.updateUI();
            this.showStatus('All images cleared', 'info');
            this.onImagesChanged(); // Hook for subclasses
            
        } catch (error) {
            this.showStatus(`Failed to clear images: ${error.message}`, 'error');
        }
    }
    
    onImagesChanged() {
        // Override in subclasses if needed
    }
    
    resetUIAfterClear() {
        document.getElementById('image-comparison-body')?.replaceChildren();
        // Reset calibration metrics display
        const metricsElement = document.getElementById('calibration-metrics');
        if (metricsElement) {
            metricsElement.style.display = 'none';
        }
        
        // Reset results display
        const placeholder = document.getElementById('results-placeholder');
        const comparisonTable = document.getElementById('image-comparison-table');
        if (placeholder) placeholder.style.display = 'block';
        if (comparisonTable) comparisonTable.style.display = 'none';
        
        // Reset progress info
        const progressInfo = document.getElementById('progress-info');
        if (progressInfo) {
            progressInfo.innerHTML = this.getDefaultProgressMessage();
        }
    }
    
    getDefaultProgressMessage() {
        return 'Upload images to see calibration results';
    }
    
    // ========================================
    // Parameter Management (Abstract)
    // ========================================
    
    async updateParameters() {
        // Abstract method - must be implemented by subclasses
        throw new Error('updateParameters() must be implemented by subclass');
    }
    
    // ========================================
    // Calibration Process (Abstract)
    // ========================================
    
    async startCalibration() {
        // Abstract method - must be implemented by subclasses
        throw new Error('startCalibration() must be implemented by subclass');
    }
    
    // ========================================
    // Results Management
    // ========================================
    
    async downloadResults() {
        if (!this.calibrationResults) return;
        
        try {
            const run = this.calibrationResults.report_id;
            const response = await fetch(`/api/export_results/${this.sessionId}?report_id=${encodeURIComponent(run)}`);
            if (!response.ok) throw Error((await response.json()).error || 'No current calibration');
            const blob = await response.blob();
            if (this.calibrationResults?.report_id !== run) return;
            
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${this.calibrationType}_calibration_results_${this.sessionId}.zip`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
            
        } catch (error) {
            this.showStatus(`Download failed: ${error.message}`, 'error');
        }
    }
    
    // ========================================
    // Image Display and UI Management
    // ========================================
    
    displayUploadedImages() {
        const placeholder = document.getElementById('results-placeholder');
        const comparisonTable = document.getElementById('image-comparison-table');
        const tableBody = document.getElementById('image-comparison-body');
        
        // Update table display
        if (this.uploadedImages.length === 0) {
            tableBody?.replaceChildren();
            if (placeholder) placeholder.style.display = 'block';
            if (comparisonTable) comparisonTable.style.display = 'none';
            return;
        }
        
        if (placeholder) placeholder.style.display = 'none';
        if (comparisonTable) comparisonTable.style.display = 'table';
        
        // Preserve exclusions when appending or removing other files.
        if (tableBody) {
            const excluded = new Set(Array.from(tableBody.querySelectorAll('.image-checkbox:not(:checked)'),
                box => box.closest('tr').querySelector('.image-name').textContent));
            tableBody.innerHTML = '';
            
            // Add select all row
            this.addSelectAllRow(tableBody);
            
            // Add image rows
            this.uploadedImages.forEach((file, index) => {
                this.addImageRow(tableBody, file, index);
                if (excluded.has(file.name)) document.getElementById(`image-${index}`).checked = false;
            });
            
            // Set up event listeners
            this.setupImageTableEventListeners();
            this.updateSelectAllState();
        }
    }
    
    addSelectAllRow(tableBody) {
        // No longer needed - select all functionality moved to header
        // This method is kept for compatibility but does nothing
    }
    
    addImageRow(tableBody, file, index) {
        const row = document.createElement('tr');
        row.innerHTML = this.getImageRowHTML(file, index);
        tableBody.appendChild(row);
        
        // Load image dimensions for this row
        this.loadImageDimensions(file.url, index);
    }
    
    getImageRowHTML(file, index) {
        // Base implementation - can be overridden by subclasses
        const columnCount = this.getTableColumnCount();
        const additionalColumns = this.getAdditionalColumns(index);
        
        return `
            <td class="image-selection-cell">
                <div class="selection-row-1">
                    <span class="image-index">${index + 1}</span>
                    <span class="image-name">${file.name}</span>
                </div>
                <div class="selection-row-2">
                    <span class="image-resolution" id="resolution-${index}">Loading...</span>
                </div>
                <div class="selection-row-3">
                    <input type="checkbox" id="image-${index}" class="image-checkbox" data-index="${index}" checked>
                    <button class="image-delete-btn" onclick="${this.getGlobalInstanceName()}.removeImage(${index})" title="Remove image">&times;</button>
                </div>
            </td>
            <td>
                <div class="comparison-image-container">
                    <img src="${file.url}" alt="Original ${index + 1}" class="comparison-image" loading="lazy" onclick="${this.getGlobalInstanceName()}.openModal('${file.url}', 'Original Image ${index + 1}')">
                </div>
            </td>
            ${additionalColumns}
        `;
    }
    
    getTableColumnCount() {
        return 4; // Base: selection, original, corner, undistorted
    }
    
    getAdditionalColumns(index) {
        // Base implementation for corner detection and undistorted columns
        return `
            <td id="corner-cell-${index}">
                <div class="image-placeholder">
                    <div class="placeholder-icon">⏳</div>
                    <div class="placeholder-text">Corner detection pending</div>
                </div>
            </td>
            <td id="undistorted-cell-${index}">
                <div class="image-placeholder">
                    <div class="placeholder-icon">⏳</div>
                    <div class="placeholder-text">Calibration needed</div>
                </div>
            </td>
        `;
    }
    
    getGlobalInstanceName() {
        // Must be implemented by subclasses to match their global variable name
        return 'baseCalib';
    }
    
    setupImageTableEventListeners() {
        // Add select all functionality
        const selectAllCheckbox = document.getElementById('select-all-checkbox');
        if (selectAllCheckbox) {
            selectAllCheckbox.onchange = (e) => {
                const imageCheckboxes = document.querySelectorAll('.image-checkbox');
                imageCheckboxes.forEach(checkbox => {
                    checkbox.checked = e.target.checked;
                });
            };
        }
        
        // Add individual checkbox listeners
        const imageCheckboxes = document.querySelectorAll('.image-checkbox');
        imageCheckboxes.forEach(checkbox => {
            checkbox.addEventListener('change', () => {
                this.updateSelectAllState();
            });
        });
    }
    
    loadImageDimensions(imageUrl, index) {
        const img = new Image();
        img.onload = () => {
            const resolutionElement = document.getElementById(`resolution-${index}`);
            if (resolutionElement) {
                resolutionElement.textContent = `${img.width} × ${img.height}`;
            }
        };
        img.onerror = () => {
            const resolutionElement = document.getElementById(`resolution-${index}`);
            if (resolutionElement) {
                resolutionElement.textContent = 'Resolution unknown';
            }
        };
        img.src = imageUrl;
    }
    
    updateSelectAllState() {
        const selectAllCheckbox = document.getElementById('select-all-checkbox');
        const imageCheckboxes = document.querySelectorAll('.image-checkbox');
        
        if (!selectAllCheckbox || imageCheckboxes.length === 0) return;
        
        const checkedCount = Array.from(imageCheckboxes).filter(cb => cb.checked).length;
        
        if (checkedCount === 0) {
            selectAllCheckbox.checked = false;
            selectAllCheckbox.indeterminate = false;
        } else if (checkedCount === imageCheckboxes.length) {
            selectAllCheckbox.checked = true;
            selectAllCheckbox.indeterminate = false;
        } else {
            selectAllCheckbox.checked = false;
            selectAllCheckbox.indeterminate = true;
        }
    }
    
    getSelectedImageIndices() {
        const imageCheckboxes = document.querySelectorAll('.image-checkbox');
        const selectedIndices = [];
        
        imageCheckboxes.forEach(checkbox => {
            if (checkbox.checked) {
                selectedIndices.push(parseInt(checkbox.dataset.index));
            }
        });
        
        return selectedIndices;
    }
    
    // ========================================
    // UI State Management
    // ========================================
    
    updateUI() {
        const hasImages = this.uploadedImages.length > 0;
        const hasResults = this.calibrationResults !== null;
        
        this.updateButtons(hasImages, hasResults);
        this.updateCalibrationButton(hasImages, hasResults);
        this.onUIUpdate(hasImages, hasResults); // Hook for subclasses
    }
    
    updateButtons(hasImages, hasResults) {
        const downloadBtn = document.getElementById('download-btn');
        const clearImagesBtn = document.getElementById('clear-all-images-btn');
        
        if (downloadBtn) downloadBtn.style.display = hasResults ? 'block' : 'none';
        if (clearImagesBtn) clearImagesBtn.style.display = hasImages ? 'block' : 'none';
    }
    
    updateCalibrationButton(hasImages, hasResults) {
        const calibrateBtn = document.getElementById('calibrate-btn');
        if (!calibrateBtn) return;
        
        const canCalibrate = this.canStartCalibration(hasImages);
        
        if (hasResults) {
            calibrateBtn.textContent = '🔄 Recalibrate';
            calibrateBtn.disabled = !canCalibrate;
        } else {
            calibrateBtn.textContent = this.getCalibrationButtonText();
            calibrateBtn.disabled = !canCalibrate;
        }
    }
    
    canStartCalibration(hasImages) {
        return hasImages; // Base implementation - can be overridden
    }
    
    getCalibrationButtonText() {
        return `Start ${this.calibrationType} Calibration`;
    }
    
    onUIUpdate(hasImages, hasResults) {
        // Hook for subclasses
    }
    
    // ========================================
    // Modal Management
    // ========================================
    
    initializeModal() {
        const modal = document.getElementById('imageModal');
        const modalClose = document.getElementById('modalClose');
        
        if (!modal || !modalClose) return;
        
        // Close modal when clicking the close button
        modalClose.addEventListener('click', () => {
            modal.style.display = 'none';
        });
        
        // Close modal when clicking outside the image
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                modal.style.display = 'none';
            }
        });
        
        // Close modal with Escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && modal.style.display === 'block') {
                modal.style.display = 'none';
            }
        });
    }
    
    openModal(imageSrc, title) {
        const modal = document.getElementById('imageModal');
        const modalImage = document.getElementById('modalImage');
        const modalTitle = document.getElementById('modalTitle');
        
        if (!modal || !modalImage || !modalTitle) return;
        
        modalImage.src = imageSrc;
        modalTitle.textContent = title;
        modal.style.display = 'block';
        
        // Prevent scrolling on the background
        document.body.style.overflow = 'hidden';
        
        // Restore scrolling when modal is closed
        const closeModal = () => {
            document.body.style.overflow = '';
            modal.style.display = 'none';
        };
        
        // Update close functionality to restore scrolling
        const modalClose = document.getElementById('modalClose');
        if (modalClose) modalClose.onclick = closeModal;
        modal.onclick = (e) => {
            if (e.target === modal) closeModal();
        };
    }
    
    // ========================================
    // Status and Messaging
    // ========================================
    
    showStatus(message, type = 'info') {
        const statusDiv = document.getElementById('calibration-status');
        if (statusDiv) {
            statusDiv.className = `status-display ${type}`;
            statusDiv.innerHTML = `<p>${message}</p>`;
        }
        
        console.log(`[${type.toUpperCase()}] ${message}`);
    }
}
