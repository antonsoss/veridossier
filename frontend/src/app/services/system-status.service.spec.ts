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
    };

    service.getStatus().subscribe((status) => expect(status).toEqual(expected));

    const request = httpTesting.expectOne('/api/system/status');
    expect(request.request.method).toBe('GET');
    request.flush(expected);
  });
});
