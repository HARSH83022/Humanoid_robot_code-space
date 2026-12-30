import React, { useState, useRef } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [recording, setRecording] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);

  const handleStartRecording = async () => {
    setError('');
    setResult(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        await submitAudio(blob, 'recording.webm');
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch (err) {
      setError('Unable to access microphone. Please allow microphone permissions and try again.');
    }
  };

  const handleStopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  };

  const submitAudio = async (audioBlob, filename) => {
    setProcessing(true);
    setError('');
    setResult(null);

    const formData = new FormData();
    formData.append('audio', audioBlob, filename);

    try {
      const response = await axios.post('http://localhost:4000/api/detect-language', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      const { language, confidence, note, offline } = response.data;
      setResult({ language, confidence, note, offline });
    } catch (err) {
      const message = err.response?.data?.error || 'Unable to process audio. Please try again.';
      setError(message);
    } finally {
      setProcessing(false);
    }
  };

  const handleFiles = async (files) => {
    if (files.length === 0) return;
    const file = files[0];
    const allowed = ['audio/mp3', 'audio/mpeg', 'audio/wav', 'audio/x-wav', 'audio/mp4', 'audio/x-m4a', 'audio/m4a'];
    if (!allowed.includes(file.type) && !file.name.match(/\.(mp3|wav|m4a)$/i)) {
      setError('Unsupported file type. Please upload MP3, WAV or M4A audio.');
      return;
    }
    setError('');
    setResult(null);
    await submitAudio(file, file.name);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    await handleFiles(e.dataTransfer.files);
  };

  const fileInputRef = useRef(null);
  const handleFileSelect = () => fileInputRef.current?.click();
  const handleFileChange = async (e) => await handleFiles(e.target.files);

  return (
    <div className="app-shell">
      <div className="card">
        <header className="hero">
          <p className="eyebrow">South African Language Detector</p>
          <h1>Identify isiZulu, isiXhosa, Sesotho, English, or Afrikaans</h1>
          <p className="summary">Record audio live or upload an existing file for instant language detection.</p>
        </header>

        <div className="controls">
          <div className="record-panel">
            <div className="record-label">Live recording</div>
            <button
              className={`record-button ${recording ? 'active' : ''}`}
              onClick={recording ? handleStopRecording : handleStartRecording}
              disabled={processing}
            >
              {recording ? 'Stop Recording' : 'Start Recording'}
            </button>
            {recording && <span className="record-status">Recording live... speak now</span>}
          </div>

          <div className="upload-panel">
            <div
              className={`dropzone ${dragActive ? 'active' : ''}`}
              onDragEnter={handleDrag}
              onDragOver={handleDrag}
              onDragLeave={handleDrag}
              onDrop={handleDrop}
              onClick={handleFileSelect}
            >
              <input
                type="file"
                ref={fileInputRef}
                className="file-input"
                accept="audio/*"
                onChange={handleFileChange}
              />
              <p>Drag & drop an audio file here, or click to browse</p>
              <span className="hint">Supported formats: MP3, WAV, M4A</span>
            </div>
          </div>
        </div>

        <div className="status-panel">
          {processing && <div className="status-chip processing">Processing... please wait</div>}
          {error && <div className="status-chip error">{error}</div>}
          {result && (
            <div className="result-card">
              <h2>Language Detected</h2>
              <p className="language-name">{result.language}</p>
              {result.confidence !== null && <p className="confidence">{result.confidence}% confidence</p>}
              {result.note && <p className="offline-note">{result.note}</p>}
              {result.offline && <p className="offline-badge">Offline fallback mode</p>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
