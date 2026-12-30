import type { DetectionResult, GeminiActionPayload, GeminiActionResponse } from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export const uploadAudio = async (file: File): Promise<DetectionResult> => {
  const formData = new FormData();
  formData.append('audio', file);

  const response = await fetch(`${API_BASE}/detect/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Upload failed');
  }

  return response.json();
};

export const submitLiveAudio = async (file: File): Promise<DetectionResult> => {
  const formData = new FormData();
  formData.append('audio', file);

  const response = await fetch(`${API_BASE}/detect/live`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Live detection failed');
  }

  return response.json();
};

export const geminiAction = async (payload: GeminiActionPayload): Promise<GeminiActionResponse> => {
  const response = await fetch(`${API_BASE}/gemini/action`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Gemini action failed');
  }

  return response.json();
};
