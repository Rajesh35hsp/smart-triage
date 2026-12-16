import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { TriageService } from './services/triage.service';
import { SampleTicket, TriageResult } from './models/triage.model';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  private readonly triageService = inject(TriageService);

  samples = signal<SampleTicket[]>([]);
  ticketText = signal<string>(
    'Hi team, my order ORD-9821 headphones arrived today with a cracked earcup! I travel tomorrow and really need a replacement sent out ASAP.',
  );
  isLoading = signal<boolean>(false);
  liveLogs = signal<string[]>([]);
  result = signal<TriageResult | null>(null);
  errorMessage = signal<string | null>(null);
  copied = signal<boolean>(false);

  async ngOnInit(): Promise<void> {
    try {
      const list = await this.triageService.getSamples();
      this.samples.set(list);
    } catch {
      // Fallback presets if Modal container is still waking up
      this.samples.set([
        {
          label: 'VIP Damaged Headphones (Auto-Approve)',
          raw_text:
            'Hi team, my order ORD-9821 headphones arrived today with a cracked earcup! I travel tomorrow and really need a replacement sent out ASAP.',
        },
        {
          label: 'Delayed Keyboard In Transit',
          raw_text:
            'Where is my mechanical keyboard from order ORD-7740? It has been stuck in transit for 6 days past the delivery date. Please refund me or fix this immediately!',
        },
        {
          label: 'Expired 42-Day Return Window',
          raw_text:
            "Hello, I bought a Smart Fitness Watch under order ORD-5512 over a month ago and decided I don't use it much. Can I get a full refund?",
        },
      ]);
    }
  }

  selectSample(sample: SampleTicket): void {
    this.ticketText.set(sample.raw_text);
  }

  async submitTicket(): Promise<void> {
    const text = this.ticketText().trim();
    if (!text || this.isLoading()) return;

    this.isLoading.set(true);
    this.errorMessage.set(null);
    this.result.set(null);
    this.liveLogs.set(['Connecting to Modal serverless multi-agent runtime...']);

    try {
      await this.triageService.streamTriage(
        text,
        (logMsg) => {
          this.liveLogs.update((prev) => {
            if (logMsg === '.' && prev.length > 0) {
              const updated = [...prev];
              updated[updated.length - 1] += '.';
              return updated;
            }
            return [...prev, logMsg];
          });
        },
        (res) => this.result.set(res),
        (errMsg) => this.errorMessage.set(errMsg)
      );
      );
    } catch (err: any) {
      this.errorMessage.set(err?.message ?? 'Unexpected error calling triage API.');
    } finally {
      this.isLoading.set(false);
    }
  }

  copyReply(): void {
    const reply = this.result()?.drafted_reply;
    if (!reply) return;
    navigator.clipboard.writeText(reply);
    this.copied.set(true);
    setTimeout(() => this.copied.set(false), 2000);
  }

  badgeClass(decision: string): string {
    if (decision === 'Auto-Refund / Replace') return 'badge-green';
    if (decision === 'Escalate to Tier-2') return 'badge-amber';
    return 'badge-blue';
  }
}
