import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { EvidenceChunk, ResponseLanguage, ValidatedClaim } from './question.service';

export interface ComparisonRequest {
  workspace_id: string;
  question: string;
  response_language?: ResponseLanguage | null;
  agencies: string[];
  document_ids: string[];
  limit?: number;
}

export interface AgencyComparison {
  agency: string;
  finding: string | null;
  abstention_reason?: string | null;
  status: 'supported' | 'insufficient_evidence';
  citations: ValidatedClaim[];
  evidence: EvidenceChunk[];
}

export interface ComparisonResponse {
  question: string;
  response_language: ResponseLanguage;
  agencies: AgencyComparison[];
}

@Injectable({ providedIn: 'root' })
export class ComparisonService {
  private readonly http = inject(HttpClient);

  compare(request: ComparisonRequest): Observable<ComparisonResponse> {
    return this.http.post<ComparisonResponse>('/api/comparisons', request);
  }
}
