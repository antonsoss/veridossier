import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { ComparisonResponse, ComparisonService } from './comparison.service';

describe('ComparisonService', () => {
  let service: ComparisonService;
  let httpTesting: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(ComparisonService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('posts a cross-agency comparison request', () => {
    const response: ComparisonResponse = {
      question: 'Compare stability expectations.',
      response_language: 'en',
      agencies: [
        {
          agency: 'Health Canada',
          finding: 'Health Canada evidence supports the finding.',
          status: 'supported',
          citations: [],
          evidence: [],
        },
        {
          agency: 'EMA',
          finding: null,
          status: 'insufficient_evidence',
          citations: [],
          evidence: [],
        },
      ],
    };

    service
      .compare({
        workspace_id: 'demo',
        question: 'Compare stability expectations.',
        agencies: ['Health Canada', 'EMA'],
        document_ids: [],
        limit: 5,
      })
      .subscribe((comparison) => expect(comparison).toEqual(response));

    const request = httpTesting.expectOne('/api/comparisons');
    expect(request.request.method).toBe('POST');
    expect(request.request.body.agencies).toEqual(['Health Canada', 'EMA']);
    request.flush(response);
  });
});
