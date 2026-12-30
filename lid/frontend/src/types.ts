export type LanguageCode = 'eng' | 'afr' | 'zul' | 'xho' | 'sot' | 'unsupported';

export interface DetectionResult {
  language: string;
  code: LanguageCode;
  confidence: number;
  transcript: string;
  processing_time: string;
}

export interface GeminiActionPayload {
  action: 'translate' | 'summarize' | 'explain' | 'ask';
  prompt?: string;
}

export interface GeminiActionResponse {
  result: string;
  action: string;
}
