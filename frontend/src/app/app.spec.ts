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
                ranking_method: 'rrf',
                reranking_candidates: null,
                answer_passage_limit: 5,
                retrieval_chunk_size_tokens: 300,
                retrieval_chunk_overlap_tokens: 60,
                generation_model: 'ggml-org/Qwen3-1.7B-GGUF:Q4_K_M',
                llama_command_available: true,
                model_checksums_recorded: true,
                model_checksums: {
                  embedding: null,
                  generation: 'a1b2'.repeat(16),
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
    expect(page.textContent).toContain('About');
    expect(page.textContent).toContain('MongoDB connected');
    const privacy = page.querySelector<HTMLDetailsElement>('.privacy-card')!;
    expect(privacy.open).toBe(false);
    expect(privacy.querySelector('summary')?.textContent).toContain('Local processing');
    expect(privacy.querySelector('summary')?.textContent).toContain('Saving question history is off.');
    expect(privacy.querySelector('dl')?.textContent).toContain('intfloat/multilingual-e5-small');
    expect(privacy.querySelector('dl')?.textContent).toContain('ggml-org/Qwen3-1.7B-GGUF:Q4_K_M');
    const entries = Array.from(privacy.querySelectorAll('dt')).map((label) => [
      label.textContent?.trim(), label.nextElementSibling?.textContent?.trim(),
    ]);
    expect(entries).toContainEqual([
      'PDF chunking',
      expect.stringMatching(/Sliding windows within each page.*Up to 300 tokens per chunk with a 60-token overlap\./s),
    ]);
    expect(entries).toContainEqual(['Answer model fingerprint (SHA-256)', 'a1b2'.repeat(16)]);
    expect(entries).toContainEqual(['Passage ranking', expect.stringMatching(/RRF.*up to 5 passages/s)]);
    expect(page.querySelector<HTMLImageElement>('.as-logo-light')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-light.svg',
    );
    expect(page.querySelector<HTMLImageElement>('.as-logo-dark')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-dark.svg',
    );
  });
});
