const videoInput = document.getElementById("videoInput");
const analyzeButton = document.getElementById("analyzeButton");
const status = document.getElementById("status");

const uploadBox = document.querySelector(".upload-box");
const playersSection = document.getElementById("playersSection");
const performanceSection = document.getElementById("performanceSection");

const selectedPlayer = document.getElementById("selectedPlayer");
const performanceResults = document.getElementById("performanceResults");
const backButton = document.getElementById("backButton");

const API_URL = "http://127.0.0.1:5000";

let isProcessing = false;

let playerPerformance = {
    "PLAYER A": {},
    "PLAYER B": {}
};


analyzeButton.addEventListener("click", async (event) => {

    event.preventDefault();

    if (isProcessing) return;

    if (!videoInput.files.length) {
        status.textContent = "Please select a video first.";
        return;
    }

    isProcessing = true;

    const formData = new FormData();

    formData.append("video", videoInput.files[0]);

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Uploading...";

    status.style.display = "block";
    status.textContent = "Uploading video. Please wait...";

    playersSection.classList.add("hidden");
    performanceSection.classList.add("hidden");

    try {

        // STEP 1: UPLOAD VIDEO

        const response = await fetch(
            `${API_URL}/upload`,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.message || "Upload failed.");
        }

        const jobId = data.job_id;

        if (!jobId) {
            throw new Error("Server did not return a job ID.");
        }

        console.log("Processing Job:", jobId);

        // STEP 2: WAIT FOR PROCESSING

        analyzeButton.textContent = "Processing...";

        let completed = false;

        while (!completed) {

            await new Promise(resolve =>
                setTimeout(resolve, 2000)
            );

            const statusResponse = await fetch(
                `${API_URL}/status/${jobId}`
            );

            const result = await statusResponse.json();

            console.log("Processing status:", result);

            if (!statusResponse.ok) {
                throw new Error(
                    result.message || "Could not check processing status."
                );
            }

            if (result.status === "queued") {

                status.textContent =
                    "Video uploaded. Waiting for analysis...";

            }

            else if (result.status === "processing") {

                status.textContent =
                    "Analyzing badminton footwork. Please wait...";

            }

            else if (result.status === "failed") {

                throw new Error(
                    result.message || "Video processing failed."
                );

            }

            else if (result.status === "completed") {

                completed = true;

                playerPerformance = {
                    "PLAYER A":
                        result.player_performance?.["PLAYER A"] || {},

                    "PLAYER B":
                        result.player_performance?.["PLAYER B"] || {}
                };

                console.log(
                    "Player performance:",
                    playerPerformance
                );

            }

        }

        // STEP 3: SHOW PLAYER SELECTION

        uploadBox.classList.add("hidden");

        status.textContent =
            "Analysis completed successfully!";

        playersSection.classList.remove("hidden");

        playersSection.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    }

    catch (error) {

        console.error("Analysis error:", error);

        status.textContent =
            "Something went wrong: " + error.message;

    }

    finally {

        isProcessing = false;

        analyzeButton.disabled = false;

        analyzeButton.textContent = "Analyze Video";

    }

});


// =========================================================
// PLAYER SELECTION
// =========================================================

document.querySelectorAll(".player-card").forEach(card => {

    card.addEventListener("click", () => {

        showPlayerPerformance(
            card.dataset.player
        );

    });

});


// =========================================================
// DISPLAY PERFORMANCE
// =========================================================

function showPlayerPerformance(player) {

    const stats = playerPerformance[player];

    selectedPlayer.textContent =
        player + " Footwork Performance";

    performanceResults.innerHTML = "";

    if (!stats || Object.keys(stats).length === 0) {

        performanceResults.textContent =
            "No performance data available.";

    }

    else {

        const total = Object.values(stats).reduce(
            (sum, value) => sum + (Number(value) || 0),
            0
        );

        const totalItem = document.createElement("div");

        totalItem.className = "performance-item";

        totalItem.innerHTML = `
            <div class="movement-name">
                Total Footwork Frames
            </div>

            <div class="movement-count">
                ${total} frames
            </div>

            <div class="movement-percentage">
                ${total > 0 ? "100.0" : "0.0"}%
            </div>
        `;

        performanceResults.appendChild(totalItem);

        Object.entries(stats).forEach(([movement, value]) => {

            const count = Number(value) || 0;

            const percentage = total > 0
                ? ((count / total) * 100).toFixed(1)
                : "0.0";

            const item = document.createElement("div");

            item.className = "performance-item";

            item.innerHTML = `
                <div class="movement-name">
                    ${movement}
                </div>

                <div class="movement-count">
                    ${count} frames
                </div>

                <div class="movement-percentage">
                    ${percentage}%
                </div>
            `;

            performanceResults.appendChild(item);

        });

    }

    playersSection.classList.add("hidden");

    performanceSection.classList.remove("hidden");

    performanceSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

}


// =========================================================
// BACK BUTTON
// =========================================================

backButton.addEventListener("click", () => {

    performanceSection.classList.add("hidden");

    playersSection.classList.remove("hidden");

    playersSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

});