import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { QuestionResponse, QuestionService } from './question.service';

describe('QuestionService', () => {
  let service: QuestionService;
  let httpTesting: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(QuestionService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('posts a local question-generation request', () => {
    const response: QuestionResponse = {
      status: 'answered',
      response_language: 'en',
      answer: 'Long-term evidence supports the proposed shelf life.',
      claims: [],
      evidence: [],
      timings_ms: {
        retrieval_ms: 10,
        generation_ms: 80,
        validation_ms: 2,
        total_ms: 92,
      },
    };

    service
      .ask({
        workspace_id: 'demo',
        question: 'What evidence supports the proposed shelf life?',
        response_language: 'en',
        agency_filters: ['Health Canada'],
        document_ids: [],
        limit: 5,
      })
      .subscribe((answer) => expect(answer).toEqual(response));

    const request = httpTesting.expectOne('/api/questions');
    expect(request.request.method).toBe('POST');
    expect(request.request.body.question).toBe('What evidence supports the proposed shelf life?');
    expect(request.request.body.agency_filters).toEqual(['Health Canada']);
    expect(request.request.body.response_language).toBe('en');
    request.flush(response);
  });

  it('loads one authoritative evidence chunk', () => {
    service.getEvidence('chunk-001').subscribe((chunk) => expect(chunk.chunk_id).toBe('chunk-001'));

    const request = httpTesting.expectOne(
      (candidate) =>
        candidate.url === '/api/evidence/chunk-001' &&
        candidate.params.get('workspace_id') === 'demo',
    );
    expect(request.request.method).toBe('GET');
    request.flush({
      chunk_id: 'chunk-001',
      document_id: 'doc-001',
      workspace_id: 'demo',
      document_title: 'Demo Guidance',
      agency: 'Health Canada',
      language: 'en',
      page_number: 1,
      passage_position: 1,
      passage_text: 'Long-term evidence supports shelf life.',
    });
  });
});
