import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { AgencyComparison, ComparisonService } from '../services/comparison.service';
import { ResponseLanguage } from '../services/question.service';
import { answerLabels } from './answer-labels';

@Component({
  selector: 'app-compare-page',
  imports: [MatButtonModule, MatFormFieldModule, MatInputModule, ReactiveFormsModule],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Cross-agency evidence</p>
      <h1>Compare regulatory positions side by side.</h1>
      <p class="lede">
        Retrieve evidence separately for each agency and see where the local library can or cannot
        support a finding.
      </p>
    </section>

    <form class="compare-panel" [formGroup]="comparisonForm" (ngSubmit)="compareAgencies()">
      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label>Comparison question</mat-label>
        <textarea
          matInput
          rows="4"
          formControlName="question"
          placeholder="Compare stability-data expectations."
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

      <fieldset class="agency-filter">
        <legend>Agencies to compare</legend>
        <div class="agency-options">
          @for (agency of agencyOptions; track agency) {
            <label class="checkbox-row">
              <input
                #agencyCheckbox
                type="checkbox"
                [checked]="selectedAgencies().includes(agency)"
                (change)="toggleAgency(agency, agencyCheckbox.checked)"
              />
              <span class="agency-badge">{{ agency }}</span>
            </label>
          }
        </div>
      </fieldset>

      <div class="compare-actions">
        <button
          mat-flat-button
          type="submit"
          [disabled]="comparisonForm.invalid || !selectedAgencies().length || isComparing()"
        >
          @if (isComparing()) {
            Comparing locally...
          } @else {
            Compare agencies
          }
        </button>
        <span>Workspace: demo · {{ selectedAgencies().length }} agencies selected</span>
      </div>

      @if (isComparing()) {
        <p class="loading-copy" role="status" aria-live="polite">
          Retrieving and validating evidence separately for each selected agency.
        </p>
      }

      <p class="privacy-note">
        Local privacy boundary: PDFs, questions, embeddings and answers stay inside this runtime.
      </p>

      @if (errorMessage()) {
        <p class="notice error" role="alert">{{ errorMessage() }}</p>
      }
    </form>

    @if (!hasCompared() && !isComparing()) {
      <section class="empty-state">
        <span class="empty-mark" aria-hidden="true">↔</span>
        <h2>No comparison yet</h2>
        <p>Select agencies and run a question to inspect evidence by regulator.</p>
      </section>
    }

    @if (hasCompared() && !comparisonRows().length && !isComparing() && !errorMessage()) {
      <section class="empty-state">
        <span class="empty-mark" aria-hidden="true">0</span>
        <h2>No rows returned</h2>
        <p>The comparison request completed, but no agency rows were returned.</p>
      </section>
    }

    @if (comparisonRows().length) {
      @let labels = answerLabels[resultLanguage()];
      <section
        class="comparison-card"
        [attr.lang]="resultLanguage()"
        [attr.aria-label]="labels.comparison"
      >
        <div class="comparison-header">
          <div>
            <p class="eyebrow">{{ labels.comparison }}</p>
            <h2 lang="">{{ currentQuestion() }}</h2>
          </div>
          <span>{{ labels.supportedCount }} ({{ supportedCount() }})</span>
        </div>

        <div class="comparison-table" role="table" [attr.aria-label]="labels.comparison">
          <div class="comparison-row table-heading" role="row">
            <span role="columnheader">{{ labels.agency }}</span>
            <span role="columnheader">{{ labels.status }}</span>
            <span role="columnheader">{{ labels.finding }}</span>
            <span role="columnheader">Citations</span>
          </div>

          @for (row of comparisonRows(); track row.agency) {
            <article
              class="comparison-row"
              role="row"
              [class.missing]="row.status === 'insufficient_evidence'"
            >
              <div role="cell">
                <span class="agency-badge">{{ row.agency }}</span>
              </div>

              <div role="cell">
                <span class="status-pill" [class.warning]="row.status === 'insufficient_evidence'">
                  {{ row.status === 'supported' ? labels.supported : labels.insufficient }}
                </span>
              </div>

              <div role="cell">
                @if (row.finding) {
                  <p class="finding">{{ row.finding }}</p>
                } @else {
                  <p class="missing-copy">{{ row.abstention_reason || labels.noFinding }}</p>
                }
              </div>

              <div role="cell" class="citation-cell">
                @if (row.citations.length) {
                  <div class="citation-chips" aria-label="Citations">
                    @for (citation of row.citations; track citation.chunk_id + citation.statement) {
                      <span class="citation-chip">
                        {{ citation.document_title }} · p. {{ citation.page_number }}
                      </span>
                    }
                  </div>
                } @else {
                  <span class="missing-copy">{{ labels.noCitation }}</span>
                }
              </div>

              <details class="evidence-details">
                <summary>
                  {{ labels.evidence }}
                  <span>{{ row.evidence.length }} passages</span>
                </summary>
                @if (row.evidence.length) {
                  <div class="evidence-stack">
                    @for (chunk of row.evidence; track chunk.chunk_id) {
                      <article>
                        <h3>{{ chunk.document_title }}</h3>
                        <p class="evidence-meta">
                          {{ chunk.agency }} · Page {{ chunk.page_number }}
                        </p>
                        <p [attr.lang]="chunk.language">{{ chunk.passage_text }}</p>
                      </article>
                    }
                  </div>
                } @else {
                  <p class="missing-copy">{{ labels.noPassages }}</p>
                }
              </details>
            </article>
          }
        </div>
      </section>
    }
  `,
  styleUrls: ['./page.scss', './compare.page.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ComparePage {
  protected readonly answerLabels = answerLabels;
  private readonly comparisonService = inject(ComparisonService);
  private readonly formBuilder = inject(FormBuilder);

  protected readonly agencyOptions = ['Health Canada', 'FDA', 'EMA'];
  protected readonly selectedAgencies = signal<string[]>(['Health Canada', 'FDA', 'EMA']);
  protected readonly comparisonRows = signal<AgencyComparison[]>([]);
  protected readonly currentQuestion = signal('');
  protected readonly resultLanguage = signal<ResponseLanguage>('en');
  protected readonly isComparing = signal(false);
  protected readonly hasCompared = signal(false);
  protected readonly errorMessage = signal<string | null>(null);
  protected readonly comparisonForm = this.formBuilder.group({
    question: ['', [Validators.required, Validators.minLength(3)]],
    responseLanguage: this.formBuilder.control<ResponseLanguage | null>(null),
  });

  protected toggleAgency(agency: string, checked: boolean): void {
    const nextAgencies = new Set(this.selectedAgencies());
    if (checked) {
      nextAgencies.add(agency);
    } else {
      nextAgencies.delete(agency);
    }
    this.selectedAgencies.set([...nextAgencies]);
  }

  protected compareAgencies(): void {
    const question = this.comparisonForm.controls.question.value?.trim();
    if (
      !question ||
      this.comparisonForm.invalid ||
      !this.selectedAgencies().length ||
      this.isComparing()
    ) {
      return;
    }

    this.isComparing.set(true);
    this.hasCompared.set(true);
    this.errorMessage.set(null);
    this.currentQuestion.set(question);
    this.comparisonRows.set([]);

    this.comparisonService
      .compare({
        workspace_id: 'demo',
        question,
        response_language: this.comparisonForm.controls.responseLanguage.value,
        agencies: this.selectedAgencies(),
        document_ids: [],
        limit: 5,
      })
      .subscribe({
        next: (response) => {
          this.currentQuestion.set(response.question);
          this.resultLanguage.set(response.response_language);
          this.comparisonRows.set(response.agencies);
          this.isComparing.set(false);
        },
        error: (error: HttpErrorResponse) => {
          this.errorMessage.set(this.readErrorMessage(error));
          this.isComparing.set(false);
        },
      });
  }

  protected supportedCount(): number {
    return this.comparisonRows().filter((row) => row.status === 'supported').length;
  }

  private readErrorMessage(error: HttpErrorResponse): string {
    const detail = error.error?.detail;
    return typeof detail === 'string' ? detail : 'The comparison could not run yet.';
  }
}
