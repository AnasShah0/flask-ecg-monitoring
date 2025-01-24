document.addEventListener("DOMContentLoaded", function() {
    var eventSource = new EventSource("/ecg_stream");
    eventSource.onmessage = function(event) {
        var plotData = JSON.parse(event.data);
        Plotly.react('ecgPlot', plotData.data, plotData.layout);
    };

    // Example function to update patient details
    window.updateDetails = function() {
        // This could be replaced with an actual data fetch or user input
        document.getElementById('patientName').textContent = 'Name: Jane Doe';
        document.getElementById('patientAge').textContent = 'Age: 50';
        document.getElementById('patientCondition').textContent = 'Condition: Observing';
    };
});
