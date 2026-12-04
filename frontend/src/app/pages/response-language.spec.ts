import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { DocumentService } from '../services/document.service';
import { ResponseLanguage } from '../services/question.service';
import { AskPage } from './ask.page';
import { ComparePage } from './compare.page';

function submitQuestion(page: HTMLElement, language: ResponseLanguage) {
  const question = page.querySelector('textarea')!;
  question.value = 'Dose?';
  question.dispatchEvent(new Event('input'));
  const select = page.querySelector('select')!;
  expect(select.selectedOptions[0].textContent).toContain('Auto');
  select.value = language;
  select.dispatchEvent(new Event('change'));
  page.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
}

describe('Answer language in Ask and Compare', () => {
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [AskPage, ComparePage],
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        { provide: DocumentService, useValue: { listDocuments: () => of([]) } },
      ],
    });
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  for (const [language, status, reason] of [
    ['en', 'Insufficient evidence', 'The documents do not answer this question.'],
    ['fr', 'Preuves insuffisantes', 'Les documents ne répondent pas à cette question.'],
  ] as const) {
    it(`displays the Ask abstention in ${language}`, () => {
      const fixture = TestBed.createComponent(AskPage);
      fixture.detectChanges();
      const page = fixture.nativeElement as HTMLElement;
      submitQuestion(page, language);
      const request = http.expectOne('/api/questions');
      expect(request.request.body.response_language).toBe(language);
      expect(request.request.body.limit).toBeUndefined();
      expect(request.request.body.document_ids).toEqual([]);
      request.flush({
        status: 'insufficient_evidence',
        response_language: language,
        answer: reason,
        claims: [],
        evidence: [],
        timings_ms: { retrieval_ms: 0, generation_ms: 0, validation_ms: 0, total_ms: 0 },
      });
      fixture.detectChanges();
      const panel = page.querySelector<HTMLElement>('.answer-panel')!;
      expect(panel.lang).toBe(language);
      expect(panel.querySelector('h2')?.textContent).toBe(status);
      expect(panel.querySelector('.answer-text')?.textContent).toBe(reason);
    });

    it(`displays the agency's own abstention in ${language}`, () => {
      const fixture = TestBed.createComponent(ComparePage);
      fixture.detectChanges();
      const page = fixture.nativeElement as HTMLElement;
      submitQuestion(page, language);
      const request = http.expectOne('/api/comparisons');
      expect(request.request.body.response_language).toBe(language);
      request.flush({
        question: 'Dose?',
        response_language: language,
        agencies: [
          {
            agency: 'Health Canada',
            status: 'insufficient_evidence',
            finding: null,
            abstention_reason: reason,
            citations: [],
            evidence: [],
          },
        ],
      });
      fixture.detectChanges();
      const panel = page.querySelector<HTMLElement>('.comparison-card')!;
      expect(panel.lang).toBe(language);
      expect(panel.querySelector('.status-pill')?.textContent?.trim()).toBe(status);
      expect(panel.querySelector('.missing-copy')?.textContent).toBe(reason);
    });
  }
});
