import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, OnInit, inject, signal } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { answerLabels } from './answer-labels';
import { DocumentService, DocumentSummary } from '../services/document.service';
import { QuestionResponse, QuestionService, ResponseLanguage } from '../services/question.service';

@Component({
  selector: 'app-ask-page',
  imports: [MatButtonModule, MatFormFieldModule, MatInputModule, ReactiveFormsModule],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Local grounded answers</p>
      <h1>Ask your private evidence base.</h1>
      <p class="lede">
        VeriDossier retrieves local passages, asks Qwen through llama.cpp, then validates every
        citation before showing an answer.
      </p>
    </section>

    <form class="ask-panel" [formGroup]="questionForm" (ngSubmit)="askQuestion()">
      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label>Question</mat-label>
        <textarea
          matInput
          rows="4"
          formControlName="question"
          placeholder="What evidence supports the proposed shelf life?"
        ></textarea>
      </mat-form-field>

      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label>Answer language / Langue de réponse</mat-label>
        <select matNativeControl formControlName="responseLanguage">
          <option [ngValue]="null">Auto / Automatique</option>
          <option value="en" lang="en">English</option>
          <option value="fr" lang="fr">Français</option>
        </select>
      </mat-form-field>

      <section class="filter-grid" aria-label="Question filters">
        <fieldset class="filter-card">
          <legend>Agency filters</legend>
          @for (agency of agencyOptions; track agency) {
            <label class="checkbox-row">
              <input
                #agencyCheckbox
                type="checkbox"
                [checked]="selectedAgencies().includes(agency)"
                (change)="toggleAgency(agency, agencyCheckbox.checked)"
              />
              {{ agency }}
            </label>
          }
        </fieldset>

        <fieldset class="filter-card">
          <legend>Document filters</legend>
          @if (documents().length) {
            @for (document of documents(); track document.document_id) {
              <label class="checkbox-row">
                <input
                  #documentCheckbox
                  type="checkbox"
                  [checked]="selectedDocumentIds().includes(document.document_id)"
                  (change)="toggleDocument(document.document_id, documentCheckbox.checked)"
                />
                {{ document.title }}
              </label>
            }
          } @else {
            <p class="muted">Upload documents in Library to filter by source.</p>
          }
        </fieldset>
      </section>

      <div class="ask-actions">
        <button mat-flat-button type="submit" [disabled]="questionForm.invalid || isAsking()">
          @if (isAsking()) {
            Generating locally...
          } @else {
            Generate supported answer
          }
        </button>
        <span>Workspace: demo · Local runtime</span>
      </div>

      @if (errorMessage()) {
        <p class="notice error" role="alert">{{ errorMessage() }}</p>
      }
    </form>

    @if (answer(); as response) {
      @let labels = answerLabels[response.response_language];
      <section
        class="answer-panel"
        [attr.lang]="response.response_language"
        [class.insufficient]="response.status === 'insufficient_evidence'"
      >
        <div class="answer-heading">
          <div>
            <p class="eyebrow">{{ labels.answerStatus }}</p>
            <h2>{{ response.status === 'answered' ? labels.answered : labels.insufficient }}</h2>
          </div>
          <span class="status-pill" [class.warning]="response.status === 'insufficient_evidence'">
            {{ labels.name }}
          </span>
        </div>

        <p class="answer-text">{{ response.answer }}</p>

        @if (response.claims.length) {
          <div class="claim-stack" [attr.aria-label]="labels.claims">
            @for (claim of response.claims; track claim.chunk_id + claim.statement) {
              <article class="claim-card">
                <p>{{ claim.statement }}</p>
                <div class="citation-chips" aria-label="Citation">
                  <span class="citation-chip"
                    >{{ claim.document_title }} · p. {{ claim.page_number }}</span
                  >
                  <span class="citation-chip">{{ claim.agency }}</span>
                </div>
                <blockquote [attr.lang]="quoteLanguage(response, claim.chunk_id)">
                  {{ claim.quote }}
                </blockquote>
              </article>
            }
          </div>
        }

        <dl class="timing-grid">
          <div>
            <dt>{{ labels.retrieval }}</dt>
            <dd>{{ response.timings_ms.retrieval_ms }} ms</dd>
          </div>
          <div>
            <dt>{{ labels.generation }}</dt>
            <dd>{{ response.timings_ms.generation_ms }} ms</dd>
          </div>
          <div>
            <dt>Validation</dt>
            <dd>{{ response.timings_ms.validation_ms }} ms</dd>
          </div>
          <div>
            <dt>Total</dt>
            <dd>{{ response.timings_ms.total_ms }} ms</dd>
          </div>
        </dl>

        @if (response.evidence.length) {
          <section class="evidence-section" [attr.aria-label]="labels.evidence">
            <h2>{{ labels.evidence }}</h2>
            @for (chunk of response.evidence; track chunk.chunk_id) {
              <details class="evidence-details">
                <summary>
                  <span>{{ chunk.document_title }}</span>
                  <span>{{ chunk.agency }} · Page {{ chunk.page_number }}</span>
                </summary>
                <p [attr.lang]="chunk.language">{{ chunk.passage_text }}</p>
              </details>
            }
          </section>
        }
      </section>
    }
  `,
  styleUrls: ['./page.scss', './ask.page.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AskPage implements OnInit {
  protected readonly answerLabels = answerLabels;
  private readonly documentService = inject(DocumentService);
  private readonly formBuilder = inject(FormBuilder);
  private readonly questionService = inject(QuestionService);

  protected readonly agencyOptions = ['Health Canada', 'FDA', 'EMA'];
  protected readonly documents = signal<DocumentSummary[]>([]);
  protected readonly selectedAgencies = signal<string[]>([]);
  protected readonly selectedDocumentIds = signal<string[]>([]);
  protected readonly answer = signal<QuestionResponse | null>(null);
  protected readonly isAsking = signal(false);
  protected readonly errorMessage = signal<string | null>(null);
  protected readonly questionForm = this.formBuilder.group({
    question: ['', [Validators.required, Validators.minLength(3)]],
    responseLanguage: this.formBuilder.control<ResponseLanguage | null>(null),
  });

  protected quoteLanguage(response: QuestionResponse, chunkId: string): string {
    return response.evidence.find((chunk) => chunk.chunk_id === chunkId)?.language ?? '';
  }

  ngOnInit(): void {
    this.documentService
      .listDocuments()
      .subscribe({ next: (documents) => this.documents.set(documents), error: () => undefined });
  }

  protected toggleAgency(agency: string, checked: boolean): void {
    this.selectedAgencies.set(this.toggled(this.selectedAgencies(), agency, checked));
  }

  protected toggleDocument(documentId: string, checked: boolean): void {
    this.selectedDocumentIds.set(this.toggled(this.selectedDocumentIds(), documentId, checked));
  }

  protected askQuestion(): void {
    const question = this.questionForm.controls.question.value?.trim();
    if (!question || this.questionForm.invalid || this.isAsking()) {
      return;
    }

    this.isAsking.set(true);
    this.errorMessage.set(null);
    this.answer.set(null);

    this.questionService
      .ask({
        workspace_id: 'demo',
        question,
        response_language: this.questionForm.controls.responseLanguage.value,
        agency_filters: this.selectedAgencies(),
        document_ids: this.selectedDocumentIds(),
        limit: 5,
      })
      .subscribe({
        next: (response) => {
          this.answer.set(response);
          this.isAsking.set(false);
        },
        error: (error: HttpErrorResponse) => {
          this.errorMessage.set(this.readErrorMessage(error));
          this.isAsking.set(false);
        },
      });
  }

  private toggled(values: string[], value: string, checked: boolean): string[] {
    const nextValues = new Set(values);
    if (checked) {
      nextValues.add(value);
    } else {
      nextValues.delete(value);
    }
    return [...nextValues];
  }

  private readErrorMessage(error: HttpErrorResponse): string {
    const detail = error.error?.detail;
    return typeof detail === 'string' ? detail : 'The local answer workflow could not run yet.';
  }
}
