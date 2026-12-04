import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface SystemStatus {
  status: 'healthy' | 'degraded';
  mongodb: 'connected' | 'disconnected';
  vector_index: 'ready' | 'not_initialized';
  local_model: 'loaded' | 'not_loaded';
  zero_egress: boolean;
  privacy_status: 'verified' | 'attention_needed';
  loopback_only: boolean;
  mongodb_loopback: boolean;
  runtime_downloads_disabled: boolean;
  query_retention: 'disabled' | 'enabled';
  assets_local: boolean;
  allowed_runtime_connections: string[];
  embedding_model: string;
  ranking_method: 'rrf' | 'rrf+bge';
  reranking_candidates: number | null;
  answer_passage_limit: number;
  retrieval_chunk_size_tokens?: number;
  retrieval_chunk_overlap_tokens?: number;
  generation_model: string;
  llama_command_available: boolean;
  model_checksums_recorded: boolean;
  model_checksums: {
    embedding: string | null;
    generation: string | null;
  };
  document_hashes_recorded: boolean;
}

@Injectable({ providedIn: 'root' })
export class SystemStatusService {
  private readonly http = inject(HttpClient);

  getStatus(): Observable<SystemStatus> {
    return this.http.get<SystemStatus>('/api/system/status');
  }
}
