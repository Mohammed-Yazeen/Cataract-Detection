document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('upload-form');
    const fileInput = document.getElementById('file-input');
    const fileName = document.getElementById('file-name');
    const loading = document.getElementById('loading');
    const results = document.querySelector('.results-section');
    const errorMessage = document.getElementById('error-message');

    fileInput.addEventListener('change', function() {
        fileName.textContent = this.files[0] ? this.files[0].name : 'No file chosen';
    });

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const file = fileInput.files[0];
        if (!file) {
            showError('Please select a file first.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        try {
            loading.style.display = 'block';
            results.style.display = 'none';
            errorMessage.style.display = 'none';

            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                document.getElementById('original-img').src = data.original_image;
                if (data.grad_cam_image) {
                    document.getElementById('grad-cam-img').src = data.grad_cam_image;
                    document.querySelector('.grad-cam-image').style.display = 'block';
                } else {
                    document.querySelector('.grad-cam-image').style.display = 'none';
                }
                document.getElementById('prediction-class').textContent = data.class;
                document.getElementById('prediction-confidence').textContent = data.confidence;
                results.style.display = 'block';
            } else {
                showError(data.error || 'An error occurred during prediction.');
            }
        } catch (error) {
            showError('An error occurred while processing your request.');
        } finally {
            loading.style.display = 'none';
        }
    });

    function showError(message) {
        errorMessage.textContent = message;
        errorMessage.style.display = 'block';
    }
}); 