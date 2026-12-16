import { Injectable } from '@angular/core';
import { environment } from '../../environments/environment';
import { SampleTicket, TriageResult } from '../models/triage.model';

@Injectable({
  providedIn: 'root',
})
export class TriageService {
  private readonly baseUrl = environment.apiBaseUrl;

  async getSamples(): Promise<SampleTicket[]> {
    const res = await fetch(`${this.baseUrl}/api/samples`);
    if (!res.ok) {
      throw new Error(`Failed to fetch sample tickets (${res.status})`);
    }
    const data = await res.json();
    return data.samples ?? [];
  }

  async streamTriage(
    rawText: string,
    onLog: (message: string) => void,
    onResult: (result: TriageResult) => void,
    onError: (errorMsg: string) => void,
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/api/triage/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ raw_text: rawText }),
    });

    if (!response.ok || !response.body) {
      throw new Error(`Server error: ${response.status} ${response.statusText}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;

        const event = JSON.parse(jsonStr);
        if (event.type === 'log') {
          onLog(event.message);
        } else if (event.type === 'result') {
          onResult(event.data as TriageResult);
        } else if (event.type === 'error') {
          onError(event.message);
        }
      }
    }
  }
}
