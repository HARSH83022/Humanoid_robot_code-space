const express = require('express');
const cors = require('cors');
const multer = require('multer');
const axios = require('axios');
const path = require('path');
require('dotenv').config();

const app = express();
const upload = multer({ storage: multer.memoryStorage() });
const port = process.env.PORT || 4000;
const HF_API_TOKEN = process.env.HF_API_TOKEN;

const languageMap = {
  zul: 'isiZulu',
  xho: 'isiXhosa',
  sot: 'Sesotho',
  afr: 'Afrikaans',
  eng: 'English',
};
const OFFLINE_FALLBACK = process.env.OFFLINE_FALLBACK === 'true';

app.use(cors());
app.use(express.json());

app.post('/api/detect-language', upload.single('audio'), async (req, res) => {
  if (!HF_API_TOKEN) {
    return res.status(500).json({ error: 'Hugging Face API token is not configured.' });
  }

  if (!req.file || !req.file.buffer) {
    return res.status(400).json({ error: 'No audio file uploaded.' });
  }

  try {
    const response = await axios.post(
      'https://api-inference.huggingface.co/models/facebook/mms-lid-126',
      req.file.buffer,
      {
        headers: {
          Authorization: `Bearer ${HF_API_TOKEN}`,
          'Content-Type': req.file.mimetype || 'application/octet-stream',
        },
        timeout: 90000,
      }
    );

    const predictions = response.data;
    if (!Array.isArray(predictions) || predictions.length === 0) {
      return res.status(502).json({ error: 'Invalid response from language detection service.' });
    }

    const topPrediction = predictions[0];
    const code = topPrediction?.label?.toLowerCase?.() || '';
    const score = typeof topPrediction?.score === 'number' ? topPrediction.score : null;
    const language = languageMap[code] || 'Other/Unknown Language';

    res.json({ language, confidence: score !== null ? Math.round(score * 1000) / 10 : null });
  } catch (error) {
    console.error('Language detection error:', error.message || error);
    if (error.response) {
      return res.status(502).json({ error: 'Hugging Face inference service error. Please try again later.' });
    }
    if (error.code === 'ENOTFOUND' || error.code === 'EAI_AGAIN') {
      if (OFFLINE_FALLBACK) {
        return res.json({
          language: 'Offline demo response',
          confidence: null,
          note: 'Hugging Face API is unreachable; using offline fallback mode for now.',
          offline: true,
        });
      }
      return res.status(502).json({ error: 'Unable to reach Hugging Face API. Please check network/DNS settings.' });
    }
    if (error.code === 'ECONNABORTED') {
      return res.status(504).json({ error: 'Request timed out. Hugging Face inference may be waking up.' });
    }
    res.status(500).json({ error: 'Unexpected server error while processing audio.' });
  }
});

app.use(express.static(path.join(__dirname, '..', 'src', 'build')));
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'src', 'build', 'index.html'));
});

app.listen(port, () => {
  console.log(`Server listening on http://localhost:${port}`);
});
