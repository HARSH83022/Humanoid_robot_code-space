import { useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { FiMic, FiUpload, FiPlay, FiTrash2 } from 'react-icons/fi';
import { uploadAudio, submitLiveAudio, geminiAction } from './services/api';
import type { DetectionResult, GeminiActionResponse } from './types';

const allowedAudioTypes = ['audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/x-m4a', 'audio/m4a', 'audio/flac', 'audio/ogg'];

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [recording, setRecording] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [processing, setProcessing] = useState(false);
  const [geminiResult, setGeminiResult] = useState<GeminiActionResponse | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [groqKey, setGroqKey] = useState(localStorage.getItem('groqApiKey') || '');
  const [geminiKey, setGeminiKey] = useState(localStorage.getItem('geminiApiKey') || '');
  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const detectHandler = async (fileToDetect: File) => {
    setError(null);
    setProcessing(true);
    setResult(null);
    setGeminiResult(null);

    try {
      const response = await uploadAudio(fileToDetect);
      setResult(response);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setProcessing(false);
    }
  };

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selected = event.target.files?.[0];
    if (!selected) return;
    if (!allowedAudioTypes.includes(selected.type)) {
      setError('Invalid audio format. Use wav, mp3, m4a, flac or ogg.');
      return;
    }
    setFile(selected);
    setAudioUrl(URL.createObjectURL(selected));
    setError(null);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const dropped = event.dataTransfer.files?.[0];
    if (!dropped) return;
    if (!allowedAudioTypes.includes(dropped.type)) {
      setError('Invalid audio format. Use wav, mp3, m4a, flac or ogg.');
      return;
    }
    setFile(dropped);
    setAudioUrl(URL.createObjectURL(dropped));
    setError(null);
  };

  const startRecording = async () => {
    setError(null);
    setGeminiResult(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      chunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        const recordedFile = new File([blob], 'recording.webm', { type: 'audio/webm' });
        setFile(recordedFile);
        setAudioUrl(URL.createObjectURL(recordedFile));
      };
      recorder.start();
      setRecording(true);
    } catch {
      setError('Microphone permission denied or unavailable.');
    }
  };

  const stopRecording = () => {
    if (!recorderRef.current) return;
    recorderRef.current.stop();
    recorderRef.current.stream.getTracks().forEach((track) => track.stop());
    setRecording(false);
  };

  const deleteRecording = () => {
    setFile(null);
    setAudioUrl(null);
    setResult(null);
    setGeminiResult(null);
    setError(null);
  };

  const runGeminiAction = async (action: 'translate' | 'summarize' | 'explain' | 'ask') => {
    if (!result) return;
    setError(null);
    setProcessing(true);
    setGeminiResult(null);
    try {
      const response = await geminiAction({ action, prompt: action === 'ask' ? 'Explain this transcript.' : undefined });
      setGeminiResult(response);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setProcessing(false);
    }
  };

  const saveSettings = () => {
    localStorage.setItem('groqApiKey', groqKey);
    localStorage.setItem('geminiApiKey', geminiKey);
    setSettingsOpen(false);
  };

  const confidenceClass = useMemo(() => {
    if (!result) return 'text-slate-300';
    if (result.confidence >= 0.9) return 'text-emerald-400';
    if (result.confidence >= 0.75) return 'text-amber-300';
    return 'text-rose-400';
  }, [result]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-7xl px-6 py-10">
        <header className="mb-10 rounded-3xl border border-white/10 bg-slate-900/80 p-8 shadow-glass backdrop-blur-xl">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <p className="text-sm uppercase tracking-[0.3em] text-cyan-300/80">LinguaDetect AI</p>
              <h1 className="mt-4 text-4xl font-semibold tracking-tight text-white">Voice Language Detection for South African Languages</h1>
              <p className="mt-3 max-w-2xl text-slate-400">Upload audio or record live voice for language detection using Groq Whisper. Gemini can optionally translate, summarize, explain, or answer questions about the transcript.</p>
            </div>
            <button onClick={() => setSettingsOpen(true)} className="inline-flex items-center justify-center rounded-2xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400">Settings</button>
          </div>
        </header>

        <main className="grid gap-8 xl:grid-cols-[1.2fr_0.8fr]">
          <section className="space-y-8">
            <div className="rounded-3xl border border-white/10 bg-slate-900/80 p-8 shadow-glass backdrop-blur-xl">
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <div>
                  <h2 className="text-2xl font-semibold text-white">Upload or Record Audio</h2>
                  <p className="mt-2 text-sm text-slate-400">Supported formats: wav, mp3, m4a, flac, ogg.</p>
                </div>
                <div className="flex items-center gap-3">
                  <button onClick={recording ? stopRecording : startRecording} className="inline-flex items-center gap-2 rounded-2xl bg-purple-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-purple-500">
                    <FiMic /> {recording ? 'Stop Recording' : 'Start Recording'}
                  </button>
                  <button onClick={deleteRecording} className="inline-flex items-center gap-2 rounded-2xl border border-white/10 bg-slate-950 px-4 py-2 text-sm text-slate-300 transition hover:bg-slate-800">
                    <FiTrash2 /> Delete
                  </button>
                </div>
              </div>

              <div className="mt-8 rounded-3xl border border-white/10 bg-slate-950/80 p-6">
                <label className="flex cursor-pointer flex-col items-center justify-center gap-4 rounded-3xl border border-dashed border-slate-700/90 bg-slate-900/80 p-12 text-center transition hover:border-cyan-400/80 hover:bg-slate-900">
                  <FiUpload className="h-8 w-8 text-cyan-300" />
                  <span className="text-sm text-slate-300">Drag & drop audio here or click to browse</span>
                  <input type="file" accept="audio/*" className="hidden" onChange={handleFileSelect} />
                </label>
                {audioUrl && (
                  <div className="mt-6 flex flex-col gap-3 rounded-3xl border border-white/10 bg-slate-950/80 p-4">
                    <audio ref={audioRef} src={audioUrl} controls className="w-full" />
                    <button onClick={() => file && detectHandler(file)} className="rounded-2xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400">Detect Language</button>
                  </div>
                )}
              </div>
            </div>

            {error && (<div className="rounded-3xl border border-rose-500/20 bg-rose-500/10 p-5 text-rose-100">{error}</div>)}

            {processing && (<div className="rounded-3xl border border-cyan-500/20 bg-cyan-500/10 p-5 text-cyan-100">Processing audio, please wait...</div>)}

            {result && (
              <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="rounded-3xl border border-white/10 bg-slate-900/80 p-8 shadow-glass backdrop-blur-xl">
                <div className="grid gap-6 lg:grid-cols-2">
                  <div className="space-y-4">
                    <div className="rounded-3xl bg-slate-950/80 p-6">
                      <p className="text-sm uppercase tracking-[0.25em] text-slate-500">Detected Language</p>
                      <h3 className="mt-3 text-3xl font-semibold text-white">{result.language}</h3>
                      <p className={`mt-2 text-sm ${confidenceClass}`}>Confidence: {(result.confidence * 100).toFixed(1)}%</p>
                    </div>

                    <div className="grid gap-4 sm:grid-cols-2">
                      <div className="rounded-3xl bg-slate-950/80 p-5">
                        <p className="text-sm text-slate-400">Language Code</p>
                        <p className="mt-2 text-lg font-semibold text-white">{result.code}</p>
                      </div>
                      <div className="rounded-3xl bg-slate-950/80 p-5">
                        <p className="text-sm text-slate-400">Processing Time</p>
                        <p className="mt-2 text-lg font-semibold text-white">{result.processing_time}</p>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-3xl bg-slate-950/80 p-6">
                    <p className="text-sm uppercase tracking-[0.25em] text-slate-500">Transcript</p>
                    <p className="mt-4 text-slate-200">{result.transcript || 'No transcript available.'}</p>
                  </div>
                </div>

                <div className="mt-6 flex flex-wrap gap-3">
                  {['translate', 'summarize', 'explain', 'ask'].map((action) => (
                    <button key={action} onClick={() => runGeminiAction(action as 'translate' | 'summarize' | 'explain' | 'ask')} className="rounded-2xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400">
                      {action === 'ask' ? 'Ask AI' : `${action.charAt(0).toUpperCase() + action.slice(1)}`}
                    </button>
                  ))}
                </div>

                {geminiResult && (
                  <div className="mt-6 rounded-3xl bg-slate-950/80 p-6">
                    <p className="text-sm uppercase tracking-[0.25em] text-slate-500">Gemini Result</p>
                    <p className="mt-4 text-slate-200">{geminiResult.result}</p>
                  </div>
                )}
              </motion.div>
            )}
          </section>

          <aside className="space-y-6">
            <div className="rounded-3xl border border-white/10 bg-slate-900/80 p-8 shadow-glass backdrop-blur-xl">
              <h2 className="text-2xl font-semibold text-white">Live Recording Controls</h2>
              <p className="mt-3 text-slate-400">Start and stop recording, replay the captured audio, and submit it for detection.</p>
              <div className="mt-6 flex flex-col gap-3">
                <button onClick={recording ? stopRecording : startRecording} className="rounded-2xl bg-violet-600 px-4 py-3 text-sm font-semibold text-white transition hover:bg-violet-500">{recording ? 'Stop Recording' : 'Start Recording'}</button>
                <button onClick={deleteRecording} className="rounded-2xl border border-white/10 bg-slate-950 px-4 py-3 text-sm text-slate-300 transition hover:bg-slate-800">Delete Recording</button>
                <button disabled={!file || processing} onClick={() => file && detectHandler(file)} className="rounded-2xl bg-cyan-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60">Detect Language</button>
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-slate-900/80 p-8 shadow-glass backdrop-blur-xl">
              <h2 className="text-2xl font-semibold text-white">Supported Languages</h2>
              <ul className="mt-4 space-y-2 text-slate-300">
                <li>English — eng</li>
                <li>Afrikaans — afr</li>
                <li>Zulu — zul</li>
                <li>Xhosa — xho</li>
                <li>Sesotho — sot</li>
              </ul>
            </div>
          </aside>
        </main>

        {settingsOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xl">
            <div className="w-full max-w-2xl rounded-3xl border border-white/10 bg-slate-900/95 p-8 shadow-glass">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-2xl font-semibold text-white">Settings</h2>
                  <p className="mt-2 text-sm text-slate-400">Store API keys in local storage for development only.</p>
                </div>
                <button onClick={() => setSettingsOpen(false)} className="text-slate-300 transition hover:text-white">Close</button>
              </div>

              <div className="mt-6 grid gap-6">
                <label className="space-y-2 text-sm text-slate-300">
                  <span>Groq API Key</span>
                  <input value={groqKey} onChange={(e) => setGroqKey(e.target.value)} className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-sm text-white outline-none focus:border-cyan-400" />
                </label>
                <label className="space-y-2 text-sm text-slate-300">
                  <span>Gemini API Key</span>
                  <input value={geminiKey} onChange={(e) => setGeminiKey(e.target.value)} className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-sm text-white outline-none focus:border-cyan-400" />
                </label>
              </div>

              <div className="mt-6 flex justify-end gap-3">
                <button onClick={saveSettings} className="rounded-2xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400">Save Settings</button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
