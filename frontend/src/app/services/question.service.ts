import { HttpClient, HttpErrorResponse, HttpParams } from '@angular/common/http';
import { Injectable, inject, signal } from '@angular/core';
import { Observable } from 'rxjs';

export type ResponseLanguage = 'en' | 'fr';

export interface QuestionRequest {
  workspace_id: string;
  question: string;
  response_language?: ResponseLanguage | null;
  history?: { question: string; answer: string; response_language: ResponseLanguage }[];
  agency_filters?: string[];
  document_ids?: string[];
  limit?: number;
}

export interface EvidenceChunk {
  chunk_id: string;
  document_id: string;
  workspace_id: string;
  document_title: string;
  agency: string;
  language: string;
  page_number: number;
  passage_position: number;
  passage_text: string;
}

export interface ValidatedClaim {
  statement: string;
  chunk_id: string;
  quote_id?: string | null;
  quote: string;
  document_title: string;
  agency: string;
  page_number: number;
}

export interface GenerationTimings {
  retrieval_ms: number;
  generation_ms: number;
  validation_ms: number;
  total_ms: number;
}

export interface QuestionResponse {
  status: 'answered' | 'insufficient_evidence' | 'clarification_needed';
  response_language: ResponseLanguage;
  answer: string;
  claims: ValidatedClaim[];
  evidence: EvidenceChunk[];
  timings_ms: GenerationTimings;
}

@Injectable({ providedIn: 'root' })
export class QuestionService {
  private readonly http = inject(HttpClient);
  readonly turns = signal<{ question: string; response: QuestionResponse }[]>([]);
  readonly pending = signal<string | null>(null);
  readonly failure = signal<{ question: string; detail: string } | null>(null);

  send(question: string, responseLanguage: ResponseLanguage | null): void {
    if (this.pending()) return;
    this.pending.set(question);
    this.failure.set(null);
    const history = this.turns().slice(-4).map(({ question, response }) => ({
      question,
      answer: response.answer.slice(0, 2_000),
      response_language: response.response_language,
    }));
    this.ask({ workspace_id: 'demo', question, response_language: responseLanguage, history }).subscribe({
      next: (response) => {
        this.turns.update((turns) => [...turns, { question, response }]);
        this.pending.set(null);
      },
      error: (error: HttpErrorResponse) => {
        const detail = error.error?.detail;
        this.failure.set({ question, detail: typeof detail === 'string' ? detail : 'The local request failed. Try again.' });
        this.pending.set(null);
      },
    });
  }

  ask(request: QuestionRequest): Observable<QuestionResponse> {
    return this.http.post<QuestionResponse>('/api/questions', request);
  }

  getEvidence(chunkId: string, workspaceId = 'demo'): Observable<EvidenceChunk> {
    const params = new HttpParams().set('workspace_id', workspaceId);
    return this.http.get<EvidenceChunk>(`/api/evidence/${chunkId}`, { params });
  }
}
