import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { answerLabels } from './answer-labels';
import { QuestionResponse, QuestionService, ResponseLanguage } from '../services/question.service';

@Component({
  selector: 'app-ask-page',
  imports: [MatButtonModule, MatFormFieldModule, MatInputModule, ReactiveFormsModule],
  template: `
    <section class="page-heading">
      <h1>Ask the library</h1>
      <p class="lede">
        Ask in English or French and follow up on an answer. Refreshing the page clears this chat.
      </p>
    </section>

    @for (turn of chat.turns(); track $index) {
      @let response = turn.response;
      <p class="user-message" aria-label="Your message">{{ turn.question }}</p>
      @let labels = answerLabels[response.response_language];
      <section
        class="answer-panel"
        [attr.lang]="response.response_language"
        [class.insufficient]="response.status === 'insufficient_evidence'"
      >
        <div class="answer-heading">
          <div>
            <p class="eyebrow">{{ labels.answerStatus }}</p>
            <h2>{{ response.status === 'answered' ? labels.answered : response.status === 'clarification_needed' ? labels.clarification : labels.noVerifiedAnswer }}</h2>
          </div>
          <span class="status-pill" [class.warning]="response.status === 'insufficient_evidence'">
            {{ labels.name }}
          </span>
        </div>

        <p class="answer-text">{{ response.answer }}</p>

        @if (response.evidence.length) {
          <details class="answer-details">
            <summary>{{ labels.evidence }} ({{ response.evidence.length }})</summary>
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

            <section class="evidence-section" [attr.aria-label]="labels.evidence">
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
          </details>
        }
      </section>
    }
    @if (chat.pending(); as question) {
      <p class="user-message" aria-label="Your message">{{ question }}</p>
      <p role="status">Searching the library…</p>
    }
    @if (chat.failure(); as failure) {
      <p class="user-message" aria-label="Your message">{{ failure.question }}</p>
      <p class="notice error" role="alert">{{ failure.detail }}
        <button type="button" (click)="editQuestion(failure.question)">Edit and retry</button>
      </p>
    }
    <form class="ask-panel" [formGroup]="questionForm" (ngSubmit)="askQuestion()">
      <mat-form-field appearance="outline" subscriptSizing="dynamic">
        <mat-label>{{ chat.turns().length ? 'Follow-up or new question' : 'Question' }}</mat-label>
        <textarea
          matInput
          rows="2"
          maxlength="2000"
          autocomplete="off"
          (keydown.enter)="onEnter($event)"
          formControlName="question"
          placeholder="Ask a question in English or French"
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

      <button mat-flat-button type="submit" [disabled]="questionForm.invalid || chat.pending()">Send</button>
    </form>
  `,
  styleUrls: ['./page.scss', './ask.page.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AskPage {
  protected readonly answerLabels = answerLabels;
  private readonly formBuilder = inject(FormBuilder);
  protected readonly chat = inject(QuestionService);

  protected readonly questionForm = this.formBuilder.group({
    question: ['', [Validators.required, Validators.maxLength(2000)]],
    responseLanguage: this.formBuilder.control<ResponseLanguage | null>(null),
  });

  protected quoteLanguage(response: QuestionResponse, chunkId: string): string {
    return response.evidence.find((chunk) => chunk.chunk_id === chunkId)?.language ?? '';
  }

  protected askQuestion(): void {
    const question = this.questionForm.controls.question.value?.trim();
    if (!question || this.questionForm.invalid || this.chat.pending()) return;
    this.chat.send(question, this.questionForm.controls.responseLanguage.value);
    this.questionForm.controls.question.reset('');
  }

  protected onEnter(event: Event): void {
    const key = event as KeyboardEvent;
    if (key.shiftKey || key.isComposing) return;
    key.preventDefault();
    this.askQuestion();
  }

  protected editQuestion(question: string): void {
    this.questionForm.controls.question.setValue(question);
    this.chat.failure.set(null);
  }
}
