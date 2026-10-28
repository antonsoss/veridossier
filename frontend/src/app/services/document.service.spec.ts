import { provideHttpClient } from '@angular/common/http';
import { HttpEventType } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { DocumentService, DocumentSummary } from './document.service';

describe('DocumentService', () => {
  let service: DocumentService;
  let httpTesting: HttpTestingController;

  const document: DocumentSummary = {
    document_id: '64df7f0f0f0f0f0f0f0f0f0f',
    title: 'Demo Guidance',
    agency: 'Health Canada',
    language: 'en',
    language_detection_method: 'local_stopword_frequency_v1',
    language_detection_confidence: 0.98,
    version_date: '2026-01-15',
    original_source_url: 'https://example.test/demo.pdf',
    local_file_path: 'runtime_data/documents/demo/hash.pdf',
    sha256_hash: 'a'.repeat(64),
    page_count: 3,
    passage_count: 6,
    ingestion_status: 'ingested',
    workspace_id: 'demo',
    created_at: '2026-01-15T00:00:00Z',
  };

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(DocumentService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('loads document summaries from the API', () => {
    service.listDocuments().subscribe((documents) => expect(documents).toEqual([document]));

    const request = httpTesting.expectOne('/api/documents');
    expect(request.request.method).toBe('GET');
    request.flush([document]);
  });

  it('uploads raw PDF bytes with metadata query params', () => {
    const file = new File([new Blob(['%PDF-1.7 demo'], { type: 'application/pdf' })], 'demo.pdf', {
      type: 'application/pdf',
    });

    service
      .uploadDocument(file, {
        agency: 'Health Canada',
        versionDate: '2026-01-15',
        sourceUrl: 'https://example.test/demo.pdf',
      })
      .subscribe((event) => {
        if (event.type === HttpEventType.Response) {
          expect(event.body).toEqual(document);
        }
      });

    const request = httpTesting.expectOne(
      (candidate) =>
        candidate.url === '/api/documents' &&
        candidate.params.get('filename') === 'demo.pdf' &&
        candidate.params.get('agency') === 'Health Canada' &&
        !candidate.params.has('language') &&
        candidate.params.get('version_date') === '2026-01-15' &&
        candidate.params.get('source_url') === 'https://example.test/demo.pdf',
    );
    expect(request.request.method).toBe('POST');
    expect(request.request.headers.get('Content-Type')).toBe('application/pdf');
    expect(request.request.body).toBe(file);
    request.flush(document);
  });

  it('deletes a document by identifier', () => {
    service
      .deleteDocument(document.document_id)
      .subscribe((response) => expect(response).toBeNull());

    const request = httpTesting.expectOne(`/api/documents/${document.document_id}`);
    expect(request.request.method).toBe('DELETE');
    request.flush(null);
  });
});
