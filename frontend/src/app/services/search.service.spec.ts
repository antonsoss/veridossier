import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { SearchResponse, SearchService } from './search.service';

describe('SearchService', () => {
  let service: SearchService;
  let httpTesting: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(SearchService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('posts a workspace-scoped hybrid search request', () => {
    const response: SearchResponse = {
      workspace_id: 'demo',
      query: 'What evidence supports the proposed shelf life?',
      results: [],
    };

    service
      .search({
        workspace_id: 'demo',
        query: 'What evidence supports the proposed shelf life?',
        agency_filters: ['Health Canada'],
        document_ids: [],
        limit: 5,
      })
      .subscribe((searchResponse) => expect(searchResponse).toEqual(response));

    const request = httpTesting.expectOne('/api/search');
    expect(request.request.method).toBe('POST');
    expect(request.request.body.workspace_id).toBe('demo');
    expect(request.request.body.agency_filters).toEqual(['Health Canada']);
    expect(request.request.body.limit).toBe(5);
    request.flush(response);
  });
});
