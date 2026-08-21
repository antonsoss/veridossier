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
    expect(page.querySelector<HTMLImageElement>('.as-logo-light')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-light.svg',
    );
    expect(page.querySelector<HTMLImageElement>('.as-logo-dark')?.getAttribute('src')).toBe(
      '/brand/logo/as-shell-compact-dark.svg',
    );
  });
});
