#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
extern const unsigned char packets_start[] asm("_binary_packets_bin_start");
extern const unsigned char packets_end[] asm("_binary_packets_bin_end");
static Packet pkt;
static float out[96];
static int32_t times_us[6][200][2][2];
static volatile float sink;
static void feed(int i){memcpy(&pkt,packets_start+i*sizeof(Packet),sizeof pkt);}
void app_main(void){
 uint32_t flash=0;esp_flash_get_size(NULL,&flash);
 esp_chip_info_t chip;esp_chip_info(&chip);
 printf("CONFIG,%d,%d,%lu,%d,%s,%u,%u,%u,%u\n",chip.model,chip.revision,(unsigned long)flash,CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,esp_get_idf_version(),(unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM),(unsigned)sizeof F,(unsigned)sizeof pkt,(unsigned)sizeof times_us);
 if(packets_end-packets_start!=200*sizeof(Packet)){puts("BAD_LENGTH");return;}
 for(int i=0;i<12;i++){feed(i);for(int k=0;k<2;k++){prepare(&pkt,k);evaluate(&pkt,k,out);sink+=out[12];}}
 printf("HEAP0,%u,%u\n",(unsigned)esp_get_free_heap_size(),(unsigned)esp_get_minimum_free_heap_size());
 fflush(stdout);vTaskDelay(pdMS_TO_TICKS(100));
 int fails=0;
 for(int r=0;r<6;r++)for(int i=0;i<200;i++){
  feed(i);
  for(int j=0;j<2;j++){
   int k=(i+r+j)%2;
   int64_t a=esp_timer_get_time();prepare(&pkt,k);int64_t b=esp_timer_get_time();
   evaluate(&pkt,k,out);int64_t c=esp_timer_get_time();
   times_us[r][i][k][0]=c-b;times_us[r][i][k][1]=c-a;
   for(int l=0;l<96;l++){if(!isfinite(out[l])||out[l]<0||out[l]>1.050001f)fails++;sink+=out[l];}
  }
  if(i%16==15)vTaskDelay(1);
 }
 printf("HEAP1,%u,%u,%u,%d\n",(unsigned)esp_get_free_heap_size(),(unsigned)esp_get_minimum_free_heap_size(),(unsigned)uxTaskGetStackHighWaterMark(NULL),fails);
 for(int r=0;r<6;r++)for(int i=0;i<200;i++)for(int k=0;k<2;k++)
  { if(k==0 && i%50==0)vTaskDelay(1); printf("T,%d,%d,%d,%d,%d,%d\n",r,i,k,(r+i+k)%2,(int)times_us[r][i][k][0],(int)times_us[r][i][k][1]); }
 for(int i=0;i<200;i++){feed(i);for(int k=0;k<2;k++){
  if(k==0 && i%4==0)vTaskDelay(1);
  prepare(&pkt,k);evaluate(&pkt,k,out);printf("V,%d,%d,",i,k);
  for(int j=0;j<96;j++){uint32_t bits;memcpy(&bits,&out[j],4);printf("%08lx",(unsigned long)bits);}
  printf("\n");
 }}
 puts("DONE");fflush(stdout);
}


