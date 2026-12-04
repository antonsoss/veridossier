import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { SystemStatus, SystemStatusService } from './system-status.service';

describe('SystemStatusService', () => {
  let service: SystemStatusService;
  let httpTesting: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(SystemStatusService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('loads the typed system status from the API', () => {
    const expected: SystemStatus = {
      status: 'healthy',
      mongodb: 'connected',
      vector_index: 'not_initialized',
      local_model: 'not_loaded',
      zero_egress: true,
      privacy_status: 'verified',
      loopback_only: true,
      mongodb_loopback: true,
      runtime_downloads_disabled: true,
      query_retention: 'disabled',
      assets_local: true,
      allowed_runtime_connections: ['127.0.0.1', 'localhost', 'local MongoDB', 'local llama.cpp'],
      embedding_model: 'intfloat/multilingual-e5-small',
      ranking_method: 'rrf+bge',
      reranking_candidates: 50,
      answer_passage_limit: 5,
      retrieval_chunk_size_tokens: 300,
      retrieval_chunk_overlap_tokens: 60,
      generation_model: 'ggml-org/Qwen3-1.7B-GGUF:Q4_K_M',
      llama_command_available: true,
      model_checksums_recorded: false,
      model_checksums: {
        embedding: null,
        generation: null,
      },
      document_hashes_recorded: true,
    };

    service.getStatus().subscribe((status) => expect(status).toEqual(expected));

    const request = httpTesting.expectOne('/api/system/status');
    expect(request.request.method).toBe('GET');
    request.flush(expected);
  });
});
