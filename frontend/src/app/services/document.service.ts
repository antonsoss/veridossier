import { HttpClient, HttpEvent, HttpHeaders, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface DocumentSummary {
  document_id: string;
  title: string;
  agency: string;
  language: string;
  language_detection_method: string;
  language_detection_confidence: number | null;
  version_date: string | null;
  original_source_url: string | null;
  local_file_path: string;
  sha256_hash: string;
  page_count: number;
  passage_count: number;
  ingestion_status: 'ingested' | 'failed';
  workspace_id: string;
  created_at: string;
}

export interface Passage {
  passage_id: string;
  document_id: string;
  workspace_id: string;
  agency: string;
  language: string;
  page_number: number;
  passage_position: number;
  passage_text: string;
}

export interface DocumentDetail extends DocumentSummary {
  passages: Passage[];
}

export interface DocumentUploadMetadata {
  agency: string;
  versionDate?: string | null;
  sourceUrl?: string | null;
}

@Injectable({ providedIn: 'root' })
export class DocumentService {
  private readonly http = inject(HttpClient);

  listDocuments(): Observable<DocumentSummary[]> {
    return this.http.get<DocumentSummary[]>('/api/documents');
  }

  getDocument(documentId: string): Observable<DocumentDetail> {
    return this.http.get<DocumentDetail>(`/api/documents/${documentId}`);
  }

  uploadDocument(
    file: File,
    metadata: DocumentUploadMetadata,
  ): Observable<HttpEvent<DocumentSummary>> {
    const params = this.buildUploadParams(file, metadata);
    const headers = new HttpHeaders({
      'Content-Type': file.type || 'application/pdf',
    });

    return this.http.post<DocumentSummary>('/api/documents', file, {
      headers,
      params,
      observe: 'events',
      reportProgress: true,
    });
  }

  deleteDocument(documentId: string): Observable<void> {
    return this.http.delete<void>(`/api/documents/${documentId}`);
  }

  private buildUploadParams(file: File, metadata: DocumentUploadMetadata): HttpParams {
    let params = new HttpParams()
      .set('filename', file.name)
      .set('agency', metadata.agency);

    if (metadata.versionDate) {
      params = params.set('version_date', metadata.versionDate);
    }
    if (metadata.sourceUrl) {
      params = params.set('source_url', metadata.sourceUrl);
    }

    return params;
  }
}
