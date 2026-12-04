import { HttpClient, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export type ResponseLanguage = 'en' | 'fr';

export interface QuestionRequest {
  workspace_id: string;
  question: string;
  response_language?: ResponseLanguage | null;
  agency_filters: string[];
  document_ids: string[];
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
  status: 'answered' | 'insufficient_evidence';
  response_language: ResponseLanguage;
  answer: string;
  claims: ValidatedClaim[];
  evidence: EvidenceChunk[];
  timings_ms: GenerationTimings;
}

@Injectable({ providedIn: 'root' })
export class QuestionService {
  private readonly http = inject(HttpClient);

  ask(request: QuestionRequest): Observable<QuestionResponse> {
    return this.http.post<QuestionResponse>('/api/questions', request);
  }

  getEvidence(chunkId: string, workspaceId = 'demo'): Observable<EvidenceChunk> {
    const params = new HttpParams().set('workspace_id', workspaceId);
    return this.http.get<EvidenceChunk>(`/api/evidence/${chunkId}`, { params });
  }
}
