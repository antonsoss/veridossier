import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { of } from 'rxjs';
import { App } from './app';
import { routes } from './app.routes';
import { SystemStatusService } from './services/system-status.service';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [
        provideRouter(routes),
        {
          provide: SystemStatusService,
          useValue: {
            getStatus: () =>
              of({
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
                generation_model: 'ggml-org/Qwen3-1.7B-GGUF:Q4_K_M',
                llama_command_available: true,
                model_checksums_recorded: false,
                model_checksums: {
                  embedding: null,
                  generation: null,
                },
                document_hashes_recorded: true,
              }),
          },
        },
      ],
    }).compileComponents();
  });

  it('renders the navigation and connected MongoDB status', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    await fixture.whenStable();
    const page = fixture.nativeElement as HTMLElement;

    expect(page.textContent).toContain('VeriDossier');
    expect(page.textContent).toContain('Library');
    expect(page.textContent).toContain('Ask');
    expect(page.textContent).toContain('Compare');
    expect(page.textContent).toContain('About');
    expect(page.textContent).toContain('MongoDB connected');
    expect(page.textContent).toContain('No external AI requests');
    expect(page.textContent).toContain('Privacy verified');
    expect(page.textContent).toContain('intfloat/multilingual-e5-small');
    expect(page.textContent).toContain('ggml-org/Qwen3-1.7B-GGUF:Q4_K_M');
    expect(page.querySelector<HTMLImageElement>('.as-logo-light')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-light.svg',
    );
    expect(page.querySelector<HTMLImageElement>('.as-logo-dark')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-dark.svg',
    );
  });
});
