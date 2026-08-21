import { HttpErrorResponse, HttpEventType } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, OnInit, inject, signal } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { provideNativeDateAdapter } from '@angular/material/core';
import { MatDatepickerModule } from '@angular/material/datepicker';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatRadioModule } from '@angular/material/radio';
import { DocumentService, DocumentSummary } from '../services/document.service';

@Component({
  selector: 'app-library-page',
  imports: [
    MatButtonModule,
    MatDatepickerModule,
    MatFormFieldModule,
    MatInputModule,
    MatRadioModule,
    ReactiveFormsModule,
  ],
  providers: [provideNativeDateAdapter()],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Evidence Zero Egress library</p>
      <h1>Turn regulated PDFs into private, page-cited intelligence.</h1>
      <p class="lede">
        Build a searchable evidence base from life-sciences documents without sending sensitive
        content outside your environment.
      </p>
    </section>

    <section class="library-layout" aria-label="Document ingestion workspace">
      <form
        class="upload-panel"
        [formGroup]="uploadForm"
        (ngSubmit)="uploadSelectedDocument(fileInput)"
      >
        <label class="upload-zone" [class.has-file]="selectedFile()" for="pdf-upload">
          <input
            #fileInput
            id="pdf-upload"
            type="file"
            accept="application/pdf"
            (change)="selectFile($event)"
          />
          <span class="empty-mark" aria-hidden="true">PDF</span>
          <span class="upload-title">
            @if (selectedFile(); as file) {
              {{ file.name }}
            } @else {
              Select a PDF
            }
          </span>
          <span class="upload-detail">
            @if (selectedFile(); as file) {
              {{ formatFileSize(file.size) }}
            } @else {
              Stored locally after ingestion
            }
          </span>
        </label>

        <div class="metadata-grid">
          <fieldset class="option-field">
            <legend>Agency</legend>
            <mat-radio-group class="radio-options" formControlName="agency" aria-label="Agency">
              @for (agency of agencyOptions; track agency) {
                <mat-radio-button [value]="agency">{{ agency }}</mat-radio-button>
              }
            </mat-radio-group>
          </fieldset>

          <fieldset class="option-field">
            <legend>Language</legend>
            <mat-radio-group class="radio-options" formControlName="language" aria-label="Language">
              @for (language of languageOptions; track language.value) {
                <mat-radio-button [value]="language.value">{{ language.label }}</mat-radio-button>
              }
            </mat-radio-group>
          </fieldset>

          <mat-form-field class="date-field" appearance="outline" subscriptSizing="dynamic">
            <mat-label>Version date</mat-label>
            <input
              matInput
              readonly
              [matDatepicker]="versionDatePicker"
              formControlName="versionDate"
            />
            <mat-datepicker-toggle matIconSuffix [for]="versionDatePicker" />
            <mat-datepicker #versionDatePicker />
          </mat-form-field>

          <mat-form-field class="text-field" appearance="outline" subscriptSizing="dynamic">
            <mat-label>Original source URL</mat-label>
            <input matInput type="url" formControlName="sourceUrl" />
          </mat-form-field>
        </div>

        @if (uploadProgress() !== null) {
          <div class="upload-progress">
            <progress max="100" [value]="uploadProgress() ?? 0"></progress>
            <span>{{ uploadProgress() }}%</span>
          </div>
        }

        @if (duplicateWarning()) {
          <p class="notice warning" role="alert">{{ duplicateWarning() }}</p>
        }

        @if (errorMessage()) {
          <p class="notice error" role="alert">{{ errorMessage() }}</p>
        }

        <div class="upload-actions">
          <button mat-flat-button type="submit" [disabled]="!canUpload()">Upload PDF</button>
          <button
            mat-button
            type="button"
            [disabled]="!selectedFile()"
            (click)="clearSelectedFile(fileInput)"
          >
            Clear
          </button>
        </div>
      </form>

      <section class="document-list" aria-label="Uploaded documents">
        <div class="list-header">
          <h2>Documents</h2>
          <span>{{ documents().length }} PDFs</span>
        </div>

        @if (isLoading()) {
          <p class="muted" role="status" aria-live="polite">Loading documents...</p>
        } @else if (!documents().length) {
          <div class="empty-state">
            <span class="empty-mark" aria-hidden="true">0</span>
            <h2>No documents yet</h2>
            <p>Upload a generated PDF to start the local evidence library.</p>
          </div>
        } @else {
          <div class="document-stack">
            @for (document of documents(); track document.document_id) {
              <article class="document-row">
                <div>
                  <div class="document-title-line">
                    <h3>{{ document.title }}</h3>
                    <span
                      class="status-pill"
                      [class.failed]="document.ingestion_status === 'failed'"
                    >
                      {{ document.ingestion_status }}
                    </span>
                  </div>
                  <p>
                    {{ document.agency }} · {{ languageLabel(document.language) }} ·
                    {{ document.version_date || 'No version date' }}
                  </p>
                  <dl>
                    <div>
                      <dt>Pages</dt>
                      <dd>{{ document.page_count }}</dd>
                    </div>
                    <div>
                      <dt>Passages</dt>
                      <dd>{{ document.passage_count }}</dd>
                    </div>
                  </dl>
                </div>

                <button
                  mat-button
                  type="button"
                  class="delete-button"
                  (click)="deleteDocument(document)"
                >
                  Delete
                </button>
              </article>
            }
          </div>
        }
      </section>
    </section>
  `,
  styleUrls: ['./page.scss', './library.page.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LibraryPage implements OnInit {
  private readonly documentService = inject(DocumentService);
  private readonly formBuilder = inject(FormBuilder);

  protected readonly agencyOptions = ['Health Canada', 'FDA', 'EMA', 'Other'];
  protected readonly languageOptions = [
    { value: 'en', label: 'English' },
    { value: 'fr', label: 'French' },
  ];
  protected readonly uploadForm = this.formBuilder.group({
    agency: ['Health Canada', Validators.required],
    language: ['en', Validators.required],
    versionDate: [null as Date | null],
    sourceUrl: [''],
  });
  protected readonly documents = signal<DocumentSummary[]>([]);
  protected readonly selectedFile = signal<File | null>(null);
  protected readonly uploadProgress = signal<number | null>(null);
  protected readonly isUploading = signal(false);
  protected readonly isLoading = signal(true);
  protected readonly duplicateWarning = signal<string | null>(null);
  protected readonly errorMessage = signal<string | null>(null);

  ngOnInit(): void {
    this.loadDocuments();
  }

  protected selectFile(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0] ?? null;
    this.duplicateWarning.set(null);
    this.errorMessage.set(null);
    this.selectedFile.set(file);
  }

  protected clearSelectedFile(input: HTMLInputElement): void {
    input.value = '';
    this.selectedFile.set(null);
    this.uploadProgress.set(null);
    this.duplicateWarning.set(null);
    this.errorMessage.set(null);
  }

  protected canUpload(): boolean {
    return Boolean(this.selectedFile()) && this.uploadForm.valid && !this.isUploading();
  }

  protected uploadSelectedDocument(input: HTMLInputElement): void {
    const file = this.selectedFile();
    if (!file || !this.canUpload()) {
      return;
    }

    const formValue = this.uploadForm.getRawValue();
    this.isUploading.set(true);
    this.uploadProgress.set(0);
    this.duplicateWarning.set(null);
    this.errorMessage.set(null);

    this.documentService
      .uploadDocument(file, {
        agency: formValue.agency || 'Health Canada',
        language: formValue.language || 'en',
        versionDate: this.formatDateForApi(formValue.versionDate),
        sourceUrl: formValue.sourceUrl || null,
      })
      .subscribe({
        next: (event) => {
          if (event.type === HttpEventType.UploadProgress && event.total) {
            this.uploadProgress.set(Math.round((event.loaded / event.total) * 100));
          }
          if (event.type === HttpEventType.Response && event.body) {
            this.documents.update((documents) => [event.body!, ...documents]);
            this.clearSelectedFile(input);
            this.uploadProgress.set(100);
          }
        },
        error: (error: HttpErrorResponse) => {
          this.isUploading.set(false);
          this.uploadProgress.set(null);
          this.duplicateWarning.set(this.readDuplicateMessage(error));
          if (!this.duplicateWarning()) {
            this.errorMessage.set(error.error?.detail ?? 'The PDF could not be uploaded.');
          }
        },
        complete: () => this.isUploading.set(false),
      });
  }

  protected deleteDocument(document: DocumentSummary): void {
    const confirmed = window.confirm(`Delete "${document.title}" from the Library?`);
    if (!confirmed) {
      return;
    }

    this.documentService.deleteDocument(document.document_id).subscribe({
      next: () => {
        this.documents.update((documents) =>
          documents.filter((current) => current.document_id !== document.document_id),
        );
      },
      error: () => this.errorMessage.set('The document could not be deleted.'),
    });
  }

  protected formatFileSize(bytes: number): string {
    if (bytes < 1024 * 1024) {
      return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  protected languageLabel(value: string): string {
    return this.languageOptions.find((language) => language.value === value)?.label ?? value;
  }

  private formatDateForApi(date: Date | string | null | undefined): string | null {
    if (!date) {
      return null;
    }
    if (typeof date === 'string') {
      return date || null;
    }

    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
  }

  private loadDocuments(): void {
    this.documentService.listDocuments().subscribe({
      next: (documents) => {
        this.documents.set(documents);
        this.isLoading.set(false);
      },
      error: () => {
        this.isLoading.set(false);
        this.errorMessage.set('The document library could not be loaded.');
      },
    });
  }

  private readDuplicateMessage(error: HttpErrorResponse): string | null {
    const detail = error.error?.detail;
    if (error.status !== 409 || detail?.code !== 'duplicate_document') {
      return null;
    }

    const duplicateTitle = detail.document?.title ? ` "${detail.document.title}"` : '';
    return `Duplicate PDF${duplicateTitle}. It is already stored in this workspace.`;
  }
}
