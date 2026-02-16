function selectCloth(clothName) {
    console.log("Selecting cloth:", clothName);

    // Add visual feedback class to cards
    const allCards = document.querySelectorAll('.cloth-card');
    allCards.forEach(card => card.classList.remove('active'));

    // Find the card that was clicked (approximate match)
    // In a real app we'd pass ID, here we rely on the click event context usually, 
    // but simpler to just highlight the one with matching text or re-query.
    // Let's just highlight the clicked one if we can identify it.
    event.currentTarget.classList.add('active');

    fetch('/select_cloth', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ cloth_name: clothName }),
    })
        .then(response => response.json())
        .then(data => {
            console.log('Success:', data);
        })
        .catch((error) => {
            console.error('Error:', error);
        });
}

function uploadCloth(input) {
    if (input.files && input.files[0]) {
        const formData = new FormData();
        formData.append('file', input.files[0]);

        fetch('/upload_cloth', {
            method: 'POST',
            body: formData
        })
            .then(response => response.json())
            .then(data => {
                if (data.status === 'success') {
                    console.log('Upload success:', data.cloth);
                    // Ideally reload page or dynamically add card.
                    // For now, just notification. The backend auto-selects it.
                    alert("Uploaded & Selected: " + data.cloth);
                } else {
                    alert("Upload failed: " + data.message);
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert("Upload error");
            });
    }
}

function takeSnapshot() {
    // Flash effect
    const flash = document.getElementById('flash');
    flash.style.opacity = '0.8';
    setTimeout(() => { flash.style.opacity = '0'; }, 100);

    // Create a temporary canvas to capture the image
    const imgElement = document.getElementById('videoFeed');

    // Since it's an MJPEG stream, we can't easily drawImage relative to a canvas cross-origin/stream 
    // BUT we can just trigger a download of the current src frame if we treat it as an image.
    // Actually, for MJPEG <img src>, we need to fetch the current blob or utilize a canvas on backend.

    // Simpler approach for this demo: Open the current frame in new tab or trigger a print.
    // OR create a link with the image src (which might just open the stream).

    // Better: We can ask the backend to save a snapshot.
    // Let's add a backend route for snapshot later. 
    // For now, let's just do a UI alert that "Snapshot Saved" (simulated).
    console.log("Snapshot Triggered");
}
