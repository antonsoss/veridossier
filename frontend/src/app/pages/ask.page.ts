import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { SearchResult, SearchService } from '../services/search.service';

@Component({
  selector: 'app-ask-page',
  imports: [MatButtonModule, MatFormFieldModule, MatInputModule, ReactiveFormsModule],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Hybrid retrieval debug</p>
      <h1>Find the evidence before generating the answer.</h1>
      <p class="lede">
        Ask a regulatory question and inspect the local passages retrieved from MongoDB and FAISS.
        No Qwen response is generated on Day 3.
      </p>
    </section>

    <form class="ask-panel" [formGroup]="searchForm" (ngSubmit)="retrieveEvidence()">
      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label>Question</mat-label>
        <textarea
          matInput
          rows="4"
          formControlName="query"
          placeholder="What evidence supports the proposed shelf life?"
        ></textarea>
      </mat-form-field>

      <div class="ask-actions">
        <button mat-flat-button type="submit" [disabled]="searchForm.invalid || isSearching()">
          @if (isSearching()) {
            Retrieving...
          } @else {
            Retrieve evidence
          }
        </button>
        <span>Workspace: demo · Limit: 6 passages</span>
      </div>

      @if (errorMessage()) {
        <p class="notice error">{{ errorMessage() }}</p>
      }
    </form>

    @if (hasSearched() && !results().length && !isSearching() && !errorMessage()) {
      <section class="empty-state">
        <span class="empty-mark" aria-hidden="true">0</span>
        <h2>No evidence found yet</h2>
        <p>Upload a PDF in Library, then retry the same question here.</p>
      </section>
    }

    @if (results().length) {
      <section class="evidence-debug" aria-label="Retrieved evidence">
        <div class="debug-heading">
          <h2>Retrieved evidence</h2>
          <span>{{ results().length }} passages</span>
        </div>

        <div class="evidence-stack">
          @for (result of results(); track result.chunk_id) {
            <article class="evidence-card">
              <div class="evidence-meta">
                <h3>{{ result.document_title }}</h3>
                <span>{{ result.agency }} · Page {{ result.page_number }}</span>
              </div>

              <dl class="rank-grid">
                <div>
                  <dt>Semantic</dt>
                  <dd>{{ rankLabel(result.semantic_rank) }}</dd>
                </div>
                <div>
                  <dt>Keyword</dt>
                  <dd>{{ rankLabel(result.keyword_rank) }}</dd>
                </div>
                <div>
                  <dt>Hybrid</dt>
                  <dd>#{{ result.hybrid_rank }}</dd>
                </div>
              </dl>

              <p>{{ result.passage_text }}</p>
            </article>
          }
        </div>
      </section>
    }
  `,
  styleUrls: ['./page.scss', './ask.page.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AskPage {
  private readonly formBuilder = inject(FormBuilder);
  private readonly searchService = inject(SearchService);

  protected readonly searchForm = this.formBuilder.group({
    query: ['', [Validators.required, Validators.minLength(3)]],
  });
  protected readonly results = signal<SearchResult[]>([]);
  protected readonly isSearching = signal(false);
  protected readonly hasSearched = signal(false);
  protected readonly errorMessage = signal<string | null>(null);

  protected retrieveEvidence(): void {
    const query = this.searchForm.controls.query.value?.trim();
    if (!query || this.searchForm.invalid || this.isSearching()) {
      return;
    }

    this.isSearching.set(true);
    this.hasSearched.set(true);
    this.errorMessage.set(null);

    this.searchService
      .search({
        workspace_id: 'demo',
        query,
        agency_filters: [],
        document_ids: [],
        limit: 6,
      })
      .subscribe({
        next: (response) => {
          this.results.set(response.results);
          this.isSearching.set(false);
        },
        error: (error: HttpErrorResponse) => {
          this.results.set([]);
          this.errorMessage.set(this.readErrorMessage(error));
          this.isSearching.set(false);
        },
      });
  }

  protected rankLabel(rank: number | null): string {
    return rank ? `#${rank}` : '—';
  }

  private readErrorMessage(error: HttpErrorResponse): string {
    const detail = error.error?.detail;
    return typeof detail === 'string' ? detail : 'The evidence search could not run yet.';
  }
}
