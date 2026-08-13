import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface SearchRequest {
  workspace_id: string;
  query: string;
  agency_filters: string[];
  document_ids: string[];
  limit: number;
}

export interface SearchResult {
  chunk_id: string;
  document_id: string;
  document_title: string;
  agency: string;
  language: string;
  page_number: number;
  passage_position: number;
  passage_text: string;
  semantic_rank: number | null;
  keyword_rank: number | null;
  hybrid_rank: number;
  hybrid_score: number;
}

export interface SearchResponse {
  workspace_id: string;
  query: string;
  results: SearchResult[];
}

@Injectable({ providedIn: 'root' })
export class SearchService {
  private readonly http = inject(HttpClient);

  search(request: SearchRequest): Observable<SearchResponse> {
    return this.http.post<SearchResponse>('/api/search', request);
  }
}
